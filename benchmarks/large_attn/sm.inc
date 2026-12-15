// Both implementations keep every position and use the same vector reductions.
// Reduce x = m * ln(2)/B + r, m=nearest integer. B=1 or 16.
// B=16 uses one 16-float register to look up pow(2, (m mod 16)/16).
alignas(64) static float frac[16];
static inline __m512 splat(float x){return _mm512_set1_ps(x);}
template<bool small>
static inline __attribute__((always_inline)) __m512 exps(__m512 x){
    x=_mm512_max_ps(x,splat(-110.f));
    constexpr float b=small?16.f:1.f;
    __m512 m=_mm512_roundscale_ps(_mm512_mul_ps(x,splat(1.4426950408889634f*b)),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    auto r=_mm512_fnmadd_ps(m,splat(0.693145751953125f/b),x);
    r=_mm512_fnmadd_ps(m,splat(1.428606765330187e-6f/b),r);
    __m512 p=splat(1.f/24);
    if constexpr(!small){
        p=_mm512_fmadd_ps(splat(1.f/40320),r,splat(1.f/5040));
        p=_mm512_fmadd_ps(p,r,splat(1.f/720));
        p=_mm512_fmadd_ps(p,r,splat(1.f/120));
        p=_mm512_fmadd_ps(p,r,splat(1.f/24));
    }
    p=_mm512_fmadd_ps(p,r,splat(1.f/6));
    p=_mm512_fmadd_ps(p,r,splat(0.5f));
    p=_mm512_fmadd_ps(p,r,splat(1.f));
    p=_mm512_fmadd_ps(p,r,splat(1.f));
    if constexpr(small){
        auto c=_mm512_permutexvar_ps(_mm512_cvtps_epi32(m),_mm512_load_ps(frac));
        p=_mm512_mul_ps(p,c);
        m=_mm512_mul_ps(m,splat(1.f/16));
    }
    return _mm512_scalef_ps(p,m);
}
template<bool small,bool full>
__attribute__((noinline)) void normalize(float *p,int end){
    auto peak=splat(-INFINITY);
    int lim=end/16*16;
    for(int j=0;j<lim;j+=16)peak=_mm512_max_ps(peak,_mm512_loadu_ps(p+j));
    const __mmask16 tail=__mmask16((1u<<(end-lim))-1);
    if(tail)peak=_mm512_max_ps(peak,_mm512_mask_loadu_ps(splat(-INFINITY),tail,p+lim));
    peak=splat(_mm512_reduce_max_ps(peak));
    auto sum=_mm512_setzero_ps();
    for(int j=0;j<lim;j+=16){
        auto z=exps<small>(_mm512_sub_ps(_mm512_loadu_ps(p+j),peak));
        _mm512_storeu_ps(p+j,z);
        sum=_mm512_add_ps(sum,z);
    }
    if(tail){
        auto z=exps<small>(_mm512_sub_ps(_mm512_mask_loadu_ps(peak,tail,p+lim),peak));
        _mm512_mask_storeu_ps(p+lim,tail,z);
        sum=_mm512_mask_add_ps(sum,tail,sum,z);
    }
    auto inv=splat(1.0f/_mm512_reduce_add_ps(sum));
    for(int j=0;j<lim;j+=16){
        auto t=_mm512_mul_ps(_mm512_loadu_ps(p+j),inv);
        if constexpr(!full){
            auto v=_mm512_castps_si512(t);
            auto b=_mm512_add_epi32(_mm512_set1_epi32(32767),_mm512_and_si512(_mm512_srli_epi32(v,16),_mm512_set1_epi32(1)));
            t=_mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(v,b),_mm512_set1_epi32(-65536)));
        }
        _mm512_storeu_ps(p+j,t);
    }
    for(int j=lim;j<end;++j){float a=p[j]*_mm512_cvtss_f32(inv);p[j]=full?a:fp(bf(a));}
}
void check_exp(){
    for(int i=0;i<16;++i)frac[i]=float(exp2(double(i)/16));
    float absolute[2]={},relative[2]={};
    for(int i=0;i<1048576;i+=16){
        alignas(64) float a[16],out[2][16];
        for(int j=0;j<16;j++)a[j]=-110.f*(i+j)/1048576;
        _mm512_store_ps(out[0],exps<false>(_mm512_load_ps(a)));
        _mm512_store_ps(out[1],exps<true>(_mm512_load_ps(a)));
        for(int j=0;j<16;++j){
            const float f=float(exp(double(a[j])));
            for(int m=0;m<2;++m){
                const float e=fabsf(out[m][j]-f);
                absolute[m]=max(absolute[m],e);
                if(f>=1.17549435e-38f)relative[m]=max(relative[m],e/f);
            }
        }
    }
    printf("exp max_abs %.9g %.9g max_rel(normal) %.9g %.9g\n",absolute[0],absolute[1],relative[0],relative[1]);
    require(max(relative[0],relative[1])<1.e-6f,"bad exponential");
}
