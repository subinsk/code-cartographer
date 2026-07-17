#include <vector>
#include <string>

int add(int a, int b) {
    return a + b;
}

class Calculator {
public:
    Calculator() : total_(0) {}

    int accumulate(int value) {
        total_ = add(total_, value);
        return total_;
    }

private:
    int total_;
};

namespace utils {
    double average(const std::vector<int>& xs) {
        int sum = 0;
        for (int x : xs) {
            sum = add(sum, x);
        }
        return static_cast<double>(sum) / xs.size();
    }
}
