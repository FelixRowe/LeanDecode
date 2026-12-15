#include "seven.inc"
int main(int argc, char **argv) {
    REQ(argc == 7);
    Codec j{};
    j.op = atoi(argv[1]);
    j.M = atoi(argv[2]);
    j.N = atoi(argv[3]);
    j.K = atoi(argv[4]);
    j.method = atoi(argv[5]);
    j.iters = atoi(argv[6]);
    j.run2();
    return 0;
}
