#include <stdio.h>
#include <math.h>
extern void vec_add_v(float *, const float *, const float *, long);
int main(void){
    long n=100; float a[100],b[100],o[100];
    for(long i=0;i<n;i++){a[i]=i*0.5f;b[i]=i*0.25f;}
    vec_add_v(o,a,b,n);
    int ok=1; for(long i=0;i<n;i++) if(fabsf(o[i]-(a[i]+b[i]))>1e-6f) ok=0;
    printf("vec_add_v %s\n", ok?"PASS":"FAIL"); return ok?0:1;
}
