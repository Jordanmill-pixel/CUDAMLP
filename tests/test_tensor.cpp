#include "tensor.h"
#include <cassert>
#include <iostream>

int main() {
    std::cout << "Testing Tensor...\n";
    Tensor t(3, 4);
    assert(t.rows == 3 && t.cols == 4);
    assert(t.total_size() == 12);
    
    t.randomize();
    float sum = 0;
    for (int i = 0; i < 12; i++) sum += t.data[i];
    std::cout << "  Random: sum=" << sum << " (should be ~0)\n";
    
    Tensor t2(t);  // copy
    assert(t2.data[0] == t.data[0]);
    assert(t2.data != t.data);  // deep copy
    
    std::cout << "All tensor tests passed!\n";
    return 0;
}
