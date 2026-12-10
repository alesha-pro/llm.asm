#include <stdio.h>
#include <math.h>
extern void relu(float *, const float *, long);
int main(void){
    long n=6; float x[6]={-2,-0.5f,0,0.5f,1,2}, o[6];
    relu(o,x,n);
    int ok=1; for(long i=0;i<n;i++){ float e=x[i]>0?x[i]:0; if(fabsf(o[i]-e)>1e-6f) ok=0; }
    printf("relu %s (o=%g,%g,%g,%g,%g,%g)\n", ok?"PASS":"FAIL", o[0],o[1],o[2],o[3],o[4],o[5]);
    return ok?0:1;
}
