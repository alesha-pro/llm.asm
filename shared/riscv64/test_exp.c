#include <stdio.h>
#include <math.h>
extern float exp_f32(float);
int main(void){
    float xs[] = {-80,-10,-5,-2,-1,-0.5f,0,0.5f,1,2,5,10,50,87};
    int ok=1; float worst=0;
    for(unsigned i=0;i<sizeof xs/sizeof xs[0];i++){
        float e=expf(xs[i]), a=exp_f32(xs[i]);
        float rel = (e>0)?fabsf(a-e)/e:fabsf(a-e);
        if(rel>worst) worst=rel;
        if(rel>1e-5f) ok=0;
        printf("  x=%g exp=%g approx=%g rel=%g\n", xs[i], e, a, rel);
    }
    printf("exp_f32 %s (worst relerr=%g)\n", ok?"PASS":"FAIL", worst);
    return ok?0:1;
}
