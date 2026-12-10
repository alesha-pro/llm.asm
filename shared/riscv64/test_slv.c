#include <stdio.h>
#include <math.h>
extern void silu_v(float *, const float *, const float *, long);
int main(void){
    long n=8; float x[8],y[8],o[8];
    for(long i=0;i<8;i++){x[i]=(i-4)*0.7f; y[i]=(i%3)-1;}
    silu_v(o,x,y,n);
    int ok=1; for(long i=0;i<8;i++){ float sig=1.0f/(1.0f+expf(-x[i])); float e=x[i]*sig*y[i]; if(fabsf(o[i]-e)>1e-4f) ok=0; }
    printf("silu_v %s\n", ok?"PASS":"FAIL"); return ok?0:1;
}
