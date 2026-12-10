#include <stdio.h>
#include <math.h>
extern int riscv_has_v(void);
extern float dot_f32_auto(const float *, const float *, long);
extern void rmsnorm_auto(float *, const float *, const float *, long, float);
extern void vec_add_auto(float *, const float *, const float *, long);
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
    printf("dispatch (has_v=%d) %s (dot=%f ref=%f)\n", riscv_has_v(), ok?"PASS":"FAIL", d, dr);
    return ok?0:1;
}
