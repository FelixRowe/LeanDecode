// Each executable links a single unrenamed upstream or patched expert object.
// Measure the real pool paths in the CPU-only build, with two workers and no host compute.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <immintrin.h>
#include <vector>
#include <random>
#include <algorithm>
#include <memory>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
using namespace strata::kernels::cpu;
namespace {
constexpr int E=8;
static_assert(H==2560 && FF==640 && BLOB==1382400 && MAXT==8);
std::vector<uint8_t> blobs(E*BLOB);
alignas(64) float dest[E][MAXT][H];
ActQ activations[MAXT];
const ActQ* ptr[MAXT];
ExpertJob jobs[E];
ExpertJobMulti batch[E];
ExpertScratchMulti ws;
using Clock=std::chrono::steady_clock;
void init(unsigned seed, int nt){
    std::mt19937 r(seed);
    for (int t=0;t<MAXT;t++) {
        float data[H];
        for (auto& val:data) {
            val=-6.f;
            for(int i=0;i<12;i++)val+=float(r()>>8)*(1.f/16777216.f);
        }
        act_quant_q8_1(data,H,activations[t]); ptr[t]=&activations[t];
    }
    int mix[E]={1,2,1,3,1,4,2,1};
    for(int e=0;e<E;e++){
        jobs[e].slot=e; jobs[e].act=ptr[0]; jobs[e].out=dest[e][0];
        jobs[e].blob=batch[e].blob=blobs.data()+e*BLOB;
        batch[e].nt=nt==0?mix[e]:nt;
        for(int t=0;t<MAXT;t++){
            batch[e].act[t]=ptr[t]; batch[e].out[t]=dest[e][t];
        }
    }
}
void execute(char mode,ExpertPool* pool) {
    if (mode=='S') pool->run_split(jobs,E);
    else if (mode=='M') pool->run_split_multi(batch,E);
    else for(int e=0;e<E;e++){
        auto& b=batch[e];
        if (b.nt==1) s2_expert_vnni_q(b.blob,*ptr[0],b.out[0],ws.single);
        else s2_expert_vnni_multi(b.blob,ptr,b.nt,b.out,ws);
    }
}
void flush_weights(){
    for(size_t i=0;i<blobs.size();i+=64)_mm_clflush(blobs.data()+i);
    _mm_clflush(&blobs.back()); _mm_mfence();
}
void trial(char mode, int nt, int cold, int round, int rep, ExpertPool* pool, std::ofstream& raw){
    const unsigned seed=200000u+round*2000u+rep*200u+(mode=='S'?100u:mode=='M'?50u:0u)+nt*2u+cold;
    init(seed,nt);
    execute(mode,pool);
    std::memset(dest,0xff,sizeof dest);
    if (cold) flush_weights();
    auto t1=Clock::now();
    execute(mode,pool);
    auto t2=Clock::now();
    const double us=std::chrono::duration<double,std::micro>(t2-t1).count();
    int bytes=0;
    for(int e=0;e<E;e++){
        int n=batch[e].nt;
        for(int t=0;t<n;t++)for(float v:dest[e][t])
            if(!std::isfinite(v))throw std::runtime_error("unwritten / nonfinite output");
        raw.write((const char*)dest[e],n*H*4);
        bytes+=n*H*4;
    }
    if(!raw)throw std::runtime_error("write failure");
    std::printf("%c,%d,%d,%d,%d,%u,%.4f,%d\n",mode,nt,cold,round,rep,seed,us,bytes/4);
}
}
int main(int argc,char**argv){
    if(argc!=6)return 2;
    std::ifstream f(argv[1],std::ios::binary);
    if(!f.read((char*)blobs.data(),blobs.size()))return 3;
    std::ofstream raw(argv[2],std::ios::binary);
    if(!cpu_features().usable())return 77;
    if (std::getenv("REVIEW_ORACLE")) expert_set_oracle_q8_0(true);
    int round=std::atoi(argv[3]), reps=std::atoi(argv[4]), full=std::atoi(argv[5]);
    if(round<0||reps<1||reps>6)return 5;
    auto once=[&](char mode,ExpertPool* pool){
        for(int rep=0;rep<reps;rep++){
            for(int nt=mode=='M'?0:1;nt<=(mode=='S'?1:full?8:4);nt++){
                if (!full && mode=='F' && nt>1)continue;
                for(int k=0;k<2;k++){
                    int cold=(k+round+rep)%2;
                    if(!full && cold==0 && mode=='M' && nt>0)continue;
                    trial(mode,nt,cold,round,rep,pool,raw);
                }
            }
        }
    };
    once('F',nullptr);
    {
        auto pool=std::make_unique<ExpertPool>(2,false,false);
        if(pool->workers()!=2)return 6;
        once('S',pool.get());
        once('M',pool.get());
    }
    raw.close();
    return raw?0:7;
}
