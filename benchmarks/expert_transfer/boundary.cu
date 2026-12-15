#define main benchmark_program
#include "moeWeightTransferBenchmark.cu"
#undef main
#include <iostream>
#include <cassert>
int main(){
    cudaStream_t stream; checkCuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    constexpr size_t capacity=131072;
    uint8_t *in,*out;
    checkCuda(cudaMalloc(&in,capacity));checkCuda(cudaMalloc(&out,capacity+64));
    std::mt19937 rng(21);
    size_t count=0, compressed=0;
    auto check = [&](Bytes const& a,int expectation=-1){
        Bytes encoded = pack(a);
        bool use=!encoded.empty();
        if(expectation!=-1&&int(use)!=expectation)throw std::runtime_error("Unexpected format");
        if(use && encoded.size()>=a.size())throw std::runtime_error("Larger compressed output");
        ++count;
        if(!use)return;
        ++compressed;
        uint32_t n=a.size(),groups=(n+255)/256;
        Bytes result(n+64,0xa7);
        for(size_t i=0;i<n;i++)result[i+32]=uint8_t(a[i]^255);
        checkCuda(cudaMemcpyAsync(out,result.data(),result.size(),cudaMemcpyHostToDevice,stream));
        checkCuda(cudaMemcpyAsync(in,encoded.data(),encoded.size(),cudaMemcpyHostToDevice,stream));
        unpack<<<(groups+7)/8,256,0,stream>>>(in,out+32,n,groups);checkCuda(cudaGetLastError());
        checkCuda(cudaMemcpyAsync(result.data(),out,result.size(),cudaMemcpyDeviceToHost,stream));
        checkCuda(cudaStreamSynchronize(stream));
        for(size_t i=0;i<result.size();++i){
            if(result[i]!=(i<32||i>=size_t(n+32)?0xa7:a[i-32]))throw std::runtime_error("Mismatch at "+std::to_string(i)+" of "+std::to_string(n));
        }
    };
    for(int n:{0,1,2,31,32,33,127,128,223,224,225,255,256,257,511,512,513,1023,1024,1025,1535,1536,1537,4096,65535}){
        check(Bytes(n,0));check(Bytes(n,255)); Bytes x(n);std::iota(x.begin(),x.end(),0);check(x,0);
    }
    for(int n=0;n<256;n++){
        Bytes b(256*40+n);
        for(size_t i=0;i<256*38;i++)b[i]=i%127;
        for(size_t i=256*38;i<b.size();i++)b[i]=127+(i%129);
        check(b,1);
    }
    for(int k:{1,2,7,63,64,126,127,128,129,220,256}){
        for(int i=0;i<12;i++){
            Bytes b(16384+rng()%8192);
            for(auto& x:b)x=rng()%k;
            check(b);
        }
    }
    for(int i=0;i<60;i++){
        Bytes b(12000+rng()%80000);
        for(auto& x:b)x=(rng()%100<i%20) ? rng()%256 : rng()%110;
        check(b);
    }
    checkCuda(cudaFree(out));checkCuda(cudaFree(in));checkCuda(cudaStreamDestroy(stream));
    std::cout<<"cases="<<count<<" compressed="<<compressed<<" fallback="<<count-compressed<<" PASS\n";
}
