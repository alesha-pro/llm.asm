#include <stdio.h>
#include <math.h>
extern void vec_add(float *, const float *, const float *, long);
int main(void){
    long n=8; float a[8],b[8],o[8];
    for(long i=0;i<n;i++){a[i]=i;b[i]=i*2;}
    vec_add(o,a,b,n);
    int ok=1; for(long i=0;i<n;i++) if(fabsf(o[i]-(a[i]+b[i]))>1e-6f) ok=0;
    printf("vec_add %s\n", ok?"PASS":"FAIL"); return ok?0:1;
}
