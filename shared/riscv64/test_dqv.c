#include <stdio.h>
extern int dot_q8(const signed char *, const signed char *, long);
extern int dot_q8_v(const signed char *, const signed char *, long);
int main(void){
    long K=64; signed char W[64],x[64];
    for(long i=0;i<K;i++){W[i]=(i%5)-2; x[i]=(i%7)-3;}
    int s=dot_q8(W,x,K), v=dot_q8_v(W,x,K);
    printf("dot_q8_v %s (scalar=%d rvv=%d)\n", s==v?"PASS":"FAIL", s, v);
    return s==v?0:1;
}
