#include <stdio.h>
#include <math.h>
#include <string.h>
extern void matmul_q8_rowsplit(const signed char*,const signed char*,const float*,float*,long,long,long);
extern void matmul_q8_range(const signed char*,const signed char*,const float*,const float*,float*,long,long,long);
extern int g_dbg_dot; extern float g_dbg_scale; extern int g_dbg_stride; extern int g_dbg_base;
int main(void){
    long K=64, rows=2; signed char W[2*64], xq[64]; float xs[2]={1,1}, ws[2]={1,1};
    static signed char Wrs[2*68];
    for(int r=0;r<2;r++){ for(int j=0;j<64;j++){ W[r*64+j]=(j%5)-2; Wrs[r*68+j]=W[r*64+j]; }
        Wrs[r*68+64]=0x00; Wrs[r*68+65]=0x3c; Wrs[r*68+66]=0x00; Wrs[r*68+67]=0x3c; }
    for(int i=0;i<64;i++) xq[i]=(i%2)?2:1;
    float a[2],b[2];
    matmul_q8_rowsplit(Wrs,xq,xs,a,K,0,rows);
    matmul_q8_range(W,xq,xs,ws,b,K,0,rows);
    int d1=0; for(int j=0;j<64;j++) d1 += W[64+j]*xq[j];
    printf("rs1=%f rg1=%f exp1=%d dot=%d scale=%f stride=%d base_byte=%d Wrs68=%d\n",
           a[1],b[1],d1,g_dbg_dot,g_dbg_scale,g_dbg_stride,g_dbg_base,Wrs[68]);
    return (fabsf(a[1]-b[1])<1e-3f)?0:1;
}
