/* Full transformer layer forward on riscv64 kernels vs a C reference.
 * matmul_q8_range takes (W, xq, xs, ws, out, K, r0, r1) -- K=DIM, not M. */
#include <stdio.h>
#include <math.h>
#include <string.h>
#define DIM 32
#define M 96
extern void rmsnorm(float*,const float*,const float*,long,float);
extern void quantize_x_q8_0(signed char*,float*,const float*,long);
extern void matmul_q8_range(const signed char*,const signed char*,const float*,const float*,float*,long,long,long);
extern void rope_apply(float*,const float*,const float*,const float*,long);
extern float dot_f32(const float*,const float*,long);
extern void softmax(float*,long);
extern void attn_vec(float*,const float*,const float*,long,long);
extern void silu_mul(float*,const float*,const float*,long);
static signed char Wq[M*DIM], Wo[DIM*DIM], Wg[DIM*DIM], Wu[DIM*DIM], Wd[DIM*DIM];
static float Sw[5] = {1,1,1,1,1};
static float rw[2*DIM], cs[DIM/2], sn[DIM/2];
static void cq(const float*x, signed char*q, float*s, long n){
    long nb=n/32; for(long b=0;b<nb;b++){ float am=0; for(int j=0;j<32;j++){float a=fabsf(x[b*32+j]); if(a>am)am=a;}
        float sc=am/127.0f; s[b]=sc; for(int j=0;j<32;j++){float r=x[b*32+j]/sc; int v=(int)lrintf(r); if(v>127)v=127; if(v<-127)v=-127; q[b*32+j]=v;} } }
static void cm(const signed char*W,const signed char*xq,const float*xs,const float*ws,float*out,long rows){
    for(long r=0;r<rows;r++){ float sum=0; for(long b=0;b<DIM/32;b++){ int d=0; for(int j=0;j<32;j++) d+=W[r*DIM+b*32+j]*xq[b*32+j]; sum+=(float)d*ws[b]*xs[b]; } out[r]=sum; } }
int main(void){
    for(long i=0;i<M*DIM;i++) Wq[i]=(i%3==0)?2:1;
    for(long i=0;i<DIM*DIM;i++){Wo[i]=(i%5==0)?2:1;Wg[i]=(i%7==0)?2:1;Wu[i]=(i%2)?1:2;Wd[i]=(i%4==0)?2:1;}
    for(long i=0;i<2*DIM;i++) rw[i]=1;
    for(long i=0;i<DIM/2;i++){cs[i]=1;sn[i]=0;}
    float x[2*DIM]; for(long i=0;i<2*DIM;i++) x[i]=sinf(i)*2;
    float h[DIM],qkv[M],q[DIM],k[DIM],v[DIM],sc[DIM],at[DIM],o[DIM],x1[2*DIM],h2[DIM],g[DIM],u[DIM],gg[DIM],d[DIM],out[2*DIM];
    signed char hq[DIM],aq[DIM],h2q[DIM],gq[DIM]; float hs[1],as[1],h2s[1],gs[1];
    rmsnorm(h,x,rw, DIM,1e-5f); quantize_x_q8_0(hq,hs,h,DIM);
    matmul_q8_range(Wq,hq,hs,Sw,qkv,DIM,0,M);
    memcpy(q,qkv,4*DIM); memcpy(k,qkv+4,4*DIM); memcpy(v,qkv+8,4*DIM);
    rope_apply(q,q,cs,sn,DIM/2); rope_apply(k,k,cs,sn,DIM/2);
    for(long j=0;j<DIM;j++) sc[j]=dot_f32(q,k+j*DIM,DIM);
    softmax(sc,DIM); attn_vec(at,sc,v,DIM,DIM);
    quantize_x_q8_0(aq,as,at,DIM); matmul_q8_range(Wo,aq,as,Sw+1,o,DIM,0,DIM);
    for(long i=0;i<DIM;i++) x1[i]=x[i]+o[i];
    rmsnorm(h2,x1,rw+DIM,DIM,1e-5f); quantize_x_q8_0(h2q,h2s,h2,DIM);
    matmul_q8_range(Wg,h2q,h2s,Sw+2,g,DIM,0,DIM); matmul_q8_range(Wu,h2q,h2s,Sw+3,u,DIM,0,DIM);
    silu_mul(gg,g,u,DIM); quantize_x_q8_0(gq,gs,gg,DIM); matmul_q8_range(Wd,gq,gs,Sw+4,d,DIM,0,DIM);
    for(long i=0;i<DIM;i++) out[i]=x1[i]+d[i];
    /* C reference */
    float rh[DIM],rqkv[M],rq[DIM],rk[DIM],rv[DIM],rsc[DIM],rat[DIM],ro[DIM],rx1[2*DIM],rh2[DIM],rg[DIM],ru[DIM],rgg[DIM],rd[DIM],rout[2*DIM];
    signed char rhq[DIM],raq[DIM],rh2q[DIM],rgq[DIM]; float rhs[1],ras[1],rh2s[1],rgs[1];
    rmsnorm(rh,x,rw,DIM,1e-5f); cq(rh,rhq,rhs,DIM); cm(Wq,rhq,rhs,Sw,rqkv,M);
    memcpy(rq,rqkv,4*DIM); memcpy(rk,rqkv+4,4*DIM); memcpy(rv,rqkv+8,4*DIM);
    rope_apply(rq,rq,cs,sn,DIM/2); rope_apply(rk,rk,cs,sn,DIM/2);
    for(long j=0;j<DIM;j++) rsc[j]=dot_f32(rq,rk+j*DIM,DIM);
    softmax(rsc,DIM); attn_vec(rat,rsc,rv,DIM,DIM);
    cq(rat,raq,ras,DIM); cm(Wo,raq,ras,Sw+1,ro,DIM);
    for(long i=0;i<DIM;i++) rx1[i]=x[i]+ro[i];
    rmsnorm(rh2,rx1,rw+DIM,DIM,1e-5f); cq(rh2,rh2q,rh2s,DIM);
    cm(Wg,rh2q,rh2s,Sw+2,rg,DIM); cm(Wu,rh2q,rh2s,Sw+3,ru,DIM); silu_mul(rgg,rg,ru,DIM);
    cq(rgg,rgq,rgs,DIM); cm(Wd,rgq,rgs,Sw+4,rd,DIM);
    for(long i=0;i<DIM;i++) rout[i]=rx1[i]+rd[i];
    int ok=1; long fm=-1; for(long i=0;i<DIM;i++) if(fabsf(out[i]-rout[i])>1e-3f){ok=0; if(fm<0)fm=i;}
    if(fm>=0) printf("first mismatch i=%ld kernel=%f ref=%f\n", fm, out[fm], rout[fm]);
    printf("riscv64 full layer forward %s\n", ok?"PASS":"FAIL");
    return ok?0:1;
}
