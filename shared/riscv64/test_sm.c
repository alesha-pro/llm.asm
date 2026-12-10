#include <stdio.h>
#include <math.h>
extern void softmax(float *, long);
int main(void) {
    float x[4] = {1,2,3,9};
    float orig[4]; for(int i=0;i<4;i++) orig[i]=x[i];
    float sum = 0;
    softmax(x, 4);
    for (int i=0;i<4;i++) sum += x[i];
    /* reference */
    float m=9, e[4], s=0; for(int i=0;i<4;i++){e[i]=expf(orig[i]-m); s+=e[i];}
    int ok = fabsf(sum-1.0f)<1e-4f;
    for (int i=0;i<4;i++) if (fabsf(x[i]-e[i]/s)>1e-4f) ok=0;
    printf("softmax %s (sum=%f x0=%f ref0=%f)\n", ok?"PASS":"FAIL", sum, x[0], e[0]/s);
    return ok?0:1;
}
