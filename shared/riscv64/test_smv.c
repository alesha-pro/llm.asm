#include <stdio.h>
#include <math.h>
extern void softmax_v(float *, long);
int main(void){
    long n=6; float x[6]={1,2,3,9,0.5f,-1}, orig[6];
    for(int i=0;i<6;i++) orig[i]=x[i];
    softmax_v(x,n);
    float m=9,e[6],s=0; for(int i=0;i<6;i++){e[i]=expf(orig[i]-m);s+=e[i];}
    float sum=0; for(int i=0;i<6;i++) sum+=x[i];
    printf("orig: %g %g %g %g %g %g\n",orig[0],orig[1],orig[2],orig[3],orig[4],orig[5]);
    printf("out : %g %g %g %g %g %g\n",x[0],x[1],x[2],x[3],x[4],x[5]);
    int ok=fabsf(sum-1.0f)<1e-4f; for(int i=0;i<6;i++) if(fabsf(x[i]-e[i]/s)>1e-4f) ok=0;
    printf("softmax_v %s (sum=%f x0=%f ref0=%f)\n", ok?"PASS":"FAIL", sum, x[0], e[0]/s);
    return ok?0:1;
}
