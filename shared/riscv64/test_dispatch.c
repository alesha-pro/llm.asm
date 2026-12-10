#include <stdio.h>
#include <math.h>
extern int riscv_has_v(void);
extern float dot_f32_auto(const float *, const float *, long);
extern void rmsnorm_auto(float *, const float *, const float *, long, float);
extern void vec_add_auto(float *, const float *, const float *, long);
extern void softmax_auto(float *, long);
extern void silu_auto(float *, const float *, const float *, long);
extern int dot_q8_auto(const signed char *, const signed char *, long);
int main(void){
    riscv_has_v();
    long n=32; float a[32],b[32],o[32],w[32];
    for(long i=0;i<n;i++){a[i]=sinf(i);b[i]=cosf(i);w[i]=1;}
    float d = dot_f32_auto(a,b,n);
    float dr=0; for(long i=0;i<n;i++) dr+=a[i]*b[i];
    rmsnorm_auto(o,a,w,n,1e-5f);
    vec_add_auto(o,a,b,n);
    int ok = fabsf(d-dr) < 1e-3f;
    for(long i=0;i<n;i++){ float e=a[i]+b[i]; if(fabsf(o[i]-e)>1e-4f) ok=0; }
    /* softmax_auto / silu_auto / dot_q8_auto */
    float sx[6]={1,2,3,9,0.5f,-1}; softmax_auto(sx,6);
    float ss=0; for(int i=0;i<6;i++) ss+=sx[i];
    if (fabsf(ss-1.0f)>1e-3f) ok=0;
    float xi[8],yi[8],oi[8];
    for(long i=0;i<8;i++){xi[i]=(i-4)*0.7f; yi[i]=(i%3)-1;}
    silu_auto(oi,xi,yi,n);
    for(long i=0;i<8;i++){ float sig=1.0f/(1.0f+expf(-xi[i])); float e=xi[i]*sig*yi[i]; if(fabsf(oi[i]-e)>1e-3f) ok=0; }
    signed char W[32],xq[32]; for(long i=0;i<32;i++){W[i]=(i%3==0)?2:1; xq[i]=(i%2)?2:1;}
    int dq = dot_q8_auto(W,xq,32);
    int dqr=0; for(int i=0;i<32;i++) dqr+=W[i]*xq[i];
    if (dq!=dqr) ok=0;
    printf("dispatch (has_v=%d) %s (dot=%f softmax_sum=%f dot_q8=%d ref=%d)\n", riscv_has_v(), ok?"PASS":"FAIL", d, ss, dq, dqr);
    return ok?0:1;
}
