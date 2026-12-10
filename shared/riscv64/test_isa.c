#include <stdio.h>
extern int riscv_has_v(void);
extern int g_has_v;
int main(void){
    int v = riscv_has_v();
    printf("riscv_has_v=%d g_has_v=%d %s\n", v, g_has_v, (v==g_has_v)?"PASS":"FAIL");
    return (v==g_has_v)?0:1;
}
