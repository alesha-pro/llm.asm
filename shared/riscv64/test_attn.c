#include <stdio.h>
#include <math.h>
extern float dot_f32(const float *, const float *, long);
extern void softmax(float *, long);
extern void attn_vec(float *, const float *, const float *, long, long);
int main(void) {
    long dim = 4, n = 3;
    float q[4] = {1,2,3,4};
    float k[12] = {1,0,0,0, 0,1,0,0, 1,1,0,0};
    float v[12] = {10,20,30,40, 50,60,70,80, 90,100,110,120};
    float scores[3], out[4], ref[4];
    for (int j=0;j<3;j++) scores[j]=dot_f32(q, k+j*4, 4);
    softmax(scores, 3);
    attn_vec(out, scores, v, n, dim);
    for (int i=0;i<4;i++){ ref[i]=0; for(int j=0;j<3;j++) ref[i]+=scores[j]*v[j*4+i]; }
    int ok=1; for(int i=0;i<4;i++) if(fabsf(out[i]-ref[i])>1e-4f) ok=0;
    printf("attn_vec %s (out0=%f ref0=%f)\n", ok?"PASS":"FAIL", out[0], ref[0]);
    return ok?0:1;
}
