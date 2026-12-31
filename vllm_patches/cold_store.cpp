#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <poll.h>
#include <memory>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <system_error>
namespace py = pybind11;

void check(int rc) {
    if (rc < 0) throw std::system_error(errno, std::generic_category());
}
struct FD {
    int n = -1;
    ~FD() { if (n >= 0) close(n); }
};
struct Mapping {
    char* p = nullptr;
    size_t size = 0;
    void init(int fd, size_t len, off_t off) {
        size = len;
        p = static_cast<char*>(mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_SHARED,fd,off));
        if (p == MAP_FAILED) check(-1);
    }
    ~Mapping() { if (p && p != MAP_FAILED) munmap(p,size); }
};
struct Lane {
    std::mutex mu;
    std::unique_ptr<char,decltype(&free)> buf{nullptr,free};
    FD fd;
    Mapping ring, sqes;
    io_uring_params params{};
    int block;
    bool healthy = true;
    static constexpr unsigned depth = 32;
    Lane(int size): block(size) {
        if (size<=0 || size%4096 || size>16777216) throw std::invalid_argument("invalid block size");
        fd.n = syscall(SYS_io_uring_setup,depth,&params);
        check(fd.n);
        if (!(params.features & IORING_FEAT_SINGLE_MMAP)) throw std::runtime_error("single mmap required");
        ring.init(fd.n,std::max(params.sq_off.array+params.sq_entries*sizeof(unsigned),params.cq_off.cqes+params.cq_entries*sizeof(io_uring_cqe)),IORING_OFF_SQ_RING);
        sqes.init(fd.n,params.sq_entries*sizeof(io_uring_sqe),IORING_OFF_SQES);
        buf.reset(static_cast<char*>(aligned_alloc(4096,size_t(block)*depth)));
        if (!buf) throw std::bad_alloc();
    }
    unsigned& word(unsigned off) { return *reinterpret_cast<unsigned*>(ring.p+off); }
    void run(int file,bool write,const std::vector<unsigned>& slots,bool* submitted=nullptr) {
        unsigned n=slots.size();
        if (!healthy || n>depth || n==0) throw std::runtime_error("invalid batch or failed lane");
        healthy=false;
        auto& sq=params.sq_off;
        auto& cq=params.cq_off;
        auto tail=word(sq.tail);
        for(unsigned i=0;i<n;i++) {
            auto j=(tail+i)&word(sq.ring_mask);
            auto& e=reinterpret_cast<io_uring_sqe*>(sqes.p)[j];
            e={};
            e.fd=file;
            e.opcode=write?IORING_OP_WRITE:IORING_OP_READ;
            e.addr=reinterpret_cast<uint64_t>(buf.get()+size_t(i)*block);
            e.len=block;
            e.off=uint64_t(slots[i])*block;
            e.user_data=i;
            reinterpret_cast<unsigned*>(ring.p+sq.array)[j]=j;
        }
        __atomic_store_n(&word(sq.tail),tail+n,__ATOMIC_RELEASE);
        unsigned sent=0;
        unsigned head=word(cq.head);
        int failure=0;
        while(sent<n) {
            unsigned submit=n-sent;
#ifdef BW_COLD_FAULT
            if(write && slots[0]==79 && buf.get()[0]==79) { failure=EIO; break; }
            if(!write && n==19) {
                if(sent) { failure=EIO; break; }
                submit=1;
            }
#endif
            int rc=syscall(SYS_io_uring_enter,fd.n,submit,0,0,nullptr,0);
            if (rc<0 && errno==EINTR) continue;
            if (rc<=0) { failure=rc<0?errno:EIO; break; }
            sent+=rc;
            if(submitted) *submitted=true;
        }
        while(__atomic_load_n(&word(cq.tail),__ATOMIC_ACQUIRE)-head<sent) {
            int rc=syscall(SYS_io_uring_enter,fd.n,0,sent,IORING_ENTER_GETEVENTS,nullptr,0);
            if (rc<0 && errno!=EINTR) {
                if(!failure) failure=errno;
                pollfd wait{fd.n,POLLIN,0};
                if(poll(&wait,1,10)!=0) usleep(1000);
            }
        }
        if(failure) {
            __atomic_store_n(&word(cq.head),head+sent,__ATOMIC_RELEASE);
            throw std::system_error(failure,std::generic_category());
        }
        int bad=block;
        uint64_t completed=0;
        bool corrupt=false;
        for(unsigned i=0;i<n;i++) {
            auto e=reinterpret_cast<io_uring_cqe*>(ring.p+cq.cqes)[(head+i)&word(cq.ring_mask)];
            if(e.user_data>=n || (completed & (1ull<<e.user_data))) corrupt=true;
            else completed|=1ull<<e.user_data;
            if(e.res!=block && bad==block) bad=e.res;
        }
        __atomic_store_n(&word(cq.head),head+n,__ATOMIC_RELEASE);
        if(corrupt) throw std::runtime_error("unmatched completion");
        healthy=true;
        if(bad!=block) throw std::runtime_error("bad completion "+std::to_string(bad));
    }
};
class Store {
    FD file;
    Lane reader,writer;
    struct Slot {
        unsigned readers=0;
        bool writing=false;
        bool ready=false;
    };
    std::mutex mu;
    std::condition_variable available;
    std::vector<Slot> table;
    unsigned capacity;
    unsigned batches=0;
    uint64_t overlap=0;
    void finish(unsigned slot,bool ok,bool count_success=true) {
        std::unique_lock lock(mu);
        table[slot].writing=false;
        table[slot].ready=ok;
        if(batches && ok && count_success) ++overlap;
        available.notify_all();
    }
    void release(const std::vector<unsigned>& selected) {
        std::unique_lock lock(mu);
        for(auto slot:selected) --table[slot].readers;
        --batches;
        available.notify_all();
    }
public:
    Store(std::string path,int block,unsigned slots):reader(block),writer(block),table(slots),capacity(slots) {
        file.n=open(path.c_str(),O_RDWR|O_CREAT|O_EXCL|O_DIRECT|O_CLOEXEC,0600);
        check(file.n);
    }
    uint64_t concurrent_writes() {
        std::lock_guard lock(mu);
        return overlap;
    }
    bool discard(unsigned slot) {
        if(slot>=capacity) throw std::invalid_argument("slot out of range");
        py::gil_scoped_release unlock;
        std::unique_lock protect(mu);
        auto& state=table[slot];
        available.wait(protect,[&]{return !state.writing;});
        if(!state.ready) return false;
        state.writing=true;
        state.ready=false;
        available.wait(protect,[&]{return !state.readers;});
        state.writing=false;
        available.notify_all();
        return true;
    }
    void put(unsigned slot,py::bytes data,bool replace=false) {
        std::string s=data;
        if (s.size()!=size_t(writer.block) || slot>=capacity) throw std::invalid_argument("size or slot");
        py::gil_scoped_release unlock;
        std::lock_guard lane(writer.mu);
        if(!writer.healthy) throw std::runtime_error("failed lane");
        bool ready=false;
        bool started=false;
        {
            std::unique_lock protect(mu);
            auto& state=table[slot];
            available.wait(protect,[&]{return !state.writing;});
            if(!replace && state.ready) throw std::invalid_argument("immutable slot");
            ready=state.ready;
            state.writing=true;
            state.ready=false;
            available.wait(protect,[&]{return !state.readers;});
        }
        try {
            const std::vector<unsigned> target{slot};
            memcpy(writer.buf.get(),s.data(),s.size());
            writer.run(file.n,true,target,&started);
        } catch(...) {
            finish(slot,ready && !started,false);
            throw;
        }
        finish(slot,true);
    }
    py::tuple get(std::vector<unsigned> ids) {
        std::vector<unsigned> slots;
        std::unordered_map<unsigned,unsigned> positions;
        std::vector<std::string> contents;
        {
            py::gil_scoped_release unlock;
            std::lock_guard lock(reader.mu);
            {
                std::lock_guard protect(mu);
                for(auto id:ids) {
                    if(id>=capacity || !table[id].ready) throw std::out_of_range("cache miss");
                    if(positions.emplace(id,slots.size()).second) slots.push_back(id);
                }
                for(auto slot:slots) ++table[slot].readers;
                ++batches;
            }
            try {
                for(size_t i=0;i<slots.size();i+=Lane::depth) {
                    size_t count=std::min(size_t(Lane::depth),slots.size()-i);
                    reader.run(file.n,false,std::vector<unsigned>(slots.begin()+i,slots.begin()+i+count));
                    for(size_t j=0;j<count;j++) contents.emplace_back(reader.buf.get()+reader.block*j,reader.block);
                }
            } catch(...) {
                release(slots);
                throw;
            }
            release(slots);
        }
        py::list out;
        std::vector<py::bytes> pages;
        for(auto& s:contents) pages.emplace_back(s);
        for(auto id:ids) out.append(pages.at(positions.at(id)));
        return py::make_tuple(out,slots.size());
    }
};
PYBIND11_MODULE(cold_store,m) {
    py::class_<Store>(m,"Store").def(py::init<std::string,int,unsigned>()).def("put",&Store::put,
        py::arg("slot"),py::arg("data"),py::arg("replace")=false).def("discard",&Store::discard).def("batch_prefetch",&Store::get).def("concurrent_writes",&Store::concurrent_writes);
}
