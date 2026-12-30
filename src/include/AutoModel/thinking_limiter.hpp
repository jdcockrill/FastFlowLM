/// \file thinking_limiter.hpp
/// \brief Counts reasoning tokens and, when the budget is used up, says which tokens must come next to end the reasoning
/// \note Needs no engine or tokenizer. AutoModel::_sample_masked() calls it for every token.
#pragma once

#include <cstddef>
#include <utility>
#include <vector>

/// \brief Limits the reasoning at the start of a reply
/// \note Only that first block is limited. A later opening marker may be ordinary text in an answer or a tool
///       argument, and forcing a close there would corrupt that text.
class thinking_limiter {
public:
    /// \brief Start counting. The prompt must have left a reasoning block open.
    /// \param budget the most reasoning tokens to allow; 0 means no limit
    /// \param close the tokens that end the reasoning; the last one is the closing marker
    void start(int budget, std::vector<int> close) {
        this->budget_ = close.empty() ? 0 : budget;
        this->used_ = 0;
        this->close_ = std::move(close);
        this->next_ = 0;
    }

    /// \brief The token that must come next, or -1 if any token may
    int forced() const {
        return this->budget_ > 0 && this->used_ >= this->budget_ ? this->close_[this->next_] : -1;
    }

    /// \brief Record each token of the reply, including forced ones
    void accept(int token) {
        if (this->budget_ <= 0) return;
        if (token == this->close_.back()) {
            this->budget_ = 0;   // the reasoning has ended, so nothing more is limited
        } else if (token == this->forced()) {
            this->next_++;
        } else if (this->used_ < this->budget_) {
            this->used_++;
        }
    }

    /// \brief Reasoning tokens so far, not counting the forced closing text
    int used() const { return this->used_; }

private:
    int budget_ = 0;   ///< 0 when there is no limit or the reasoning has ended
    int used_ = 0;
    std::vector<int> close_;
    size_t next_ = 0;   ///< index in close_ of the next token to force
};
