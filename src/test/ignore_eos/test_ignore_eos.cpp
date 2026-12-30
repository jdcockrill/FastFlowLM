/// \file test_ignore_eos.cpp
/// \brief Grammar that allows only EOS, with ignore_eos set, must sample a
///        non-EOS token and drop the constraint; a speculative verify row
///        (_sample_row) masks EOS the same way, counting min_tokens from the
///        rows committed before it. A used-up thinking budget ends the reasoning
///        on both paths, and never writes into a tool argument. No NPU.
#include "AutoModel/automodel.hpp"
#include "chat/chat_grammar.hpp"
#include "chat/decode_constraint.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// The real tokenizer links the Rust tokenizers library, and the real builtin
// registry pulls in every NPU engine. This test calls _sample, _sample_row, and _sample_draft, so both
// stay empty, the same way src/test/model_backend stubs the registry.
Tokenizer::Tokenizer(const std::string&) : is_doubled_encoded(false) {}
Tokenizer::~Tokenizer() = default;
std::vector<int> Tokenizer::encode(const std::string&) { return {}; }
std::string Tokenizer::decode(const std::vector<int>&) { return {}; }
std::string Tokenizer::run_time_decoder(int) { return {}; }

namespace flm::backend {
void register_builtin_backends(BackendRegistry&) {}
}

namespace {

int failures = 0;

/// \brief A grammar whose only legal token is EOS.
class eos_only_constraint : public decode_constraint {
public:
    eos_only_constraint(size_t vocab, int eos) : vocab_(vocab), eos_(eos) {}

    bool fill_mask(std::vector<uint32_t>& mask) override {
        mask.assign((vocab_ + 31) / 32, 0u);
        if (eos_ >= 0 && static_cast<size_t>(eos_) < vocab_) {
            mask[static_cast<size_t>(eos_) / 32] |= 1u << (eos_ % 32);
        }
        return true;
    }

    void accept(int) override {}

private:
    size_t vocab_;
    int eos_;
};

/// \brief Exposes _sample without loading a model.
class sample_probe : public AutoModel {
public:
    sample_probe() : AutoModel(nullptr, "ignore-eos-test") { this->bos_token_id = -1; }

    std::string generate(chat_meta_info_t&, int, std::ostream&, std::function<bool()>) override {
        return {};
    }
    bool insert(chat_meta_info_t&, lm_uniform_input_t&, std::function<bool()>) override {
        return false;
    }
    std::string generate_with_prompt(chat_meta_info_t&, lm_uniform_input_t&, int, std::ostream&) override {
        return {};
    }
    std::string apply_chat_template(nlohmann::ordered_json&, nlohmann::ordered_json, bool) override {
        return {};
    }
    std::string thinking_budget_close() const override { return this->close; }
    std::vector<int> encode_text(const std::string&) override { return {6, 7}; }

    /// \brief Starts a turn whose prompt ends with tail
    void begin_turn(chat_meta_info_t& meta, const std::string& tail) {
        this->chat_format = chat_format_make(chat_format_kind::QWEN_XML, true);
        meta.continue_final_message = true;   // uses the tail as plain text, so no tokenizer is needed
        this->continued_turn_ = tail;
        this->_begin_turn(meta, {});
    }

    std::string close = "close";

    int sample(buffer<bf16>& logits, chat_meta_info_t& meta, int vocab, int eos) {
        sampler_config config;
        config.top_k = 1;
        config.top_p = 1.0f;
        config.min_p = 0.0f;
        config.temperature = 0.0f;
        config.rep_penalty = 1.0f;
        config.freq_penalty = 0.0f;
        config.pre_penalty = 0.0f;
        config.repeat_last_n = 0;
        this->eos_token_ids = {eos};
        this->sampler = std::make_unique<Sampler>(vocab, config);
        return this->_sample(logits, meta);
    }

    /// \brief a sampling sampler (top_k 20, temperature 1, seeded) for row()
    void use_sampling(int vocab, int eos) {
        sampler_config config;
        config.top_k = 20;
        config.top_p = 1.0f;
        config.min_p = 0.0f;
        config.temperature = 1.0f;
        config.has_rng_seed = true;
        config.rng_seed = 99;
        config.repeat_last_n = 0;
        this->eos_token_ids = {eos};
        this->sampler = std::make_unique<Sampler>(vocab, config);
    }

    int row(const std::vector<float>& logits, chat_meta_info_t& meta, int ahead, bool greedy) {
        return this->_sample_row(logits.data(), static_cast<int>(logits.size()), meta, ahead, greedy);
    }

    std::vector<int> draft(const std::vector<bf16>& rows, int vocab, const std::vector<int>& drafts,
                           chat_meta_info_t& meta) {
        return this->_sample_draft(rows.data(), vocab, drafts.data(), static_cast<int>(drafts.size()), meta);
    }
};

/// \brief Allows a fixed set of tokens and records what it is told.
class set_constraint : public decode_constraint {
public:
    set_constraint(size_t vocab, std::vector<int> ids) : vocab_(vocab), ids_(std::move(ids)) {}

    bool fill_mask(std::vector<uint32_t>& mask) override {
        mask.assign((vocab_ + 31) / 32, 0u);
        for (int id : ids_) mask[static_cast<size_t>(id) / 32] |= 1u << (id % 32);
        return true;
    }

    void accept(int token) override { accepted.push_back(token); }

    std::vector<int> accepted;

private:
    size_t vocab_;
    std::vector<int> ids_;
};

class sequence_constraint : public decode_constraint {
public:
    explicit sequence_constraint(std::vector<int> expected) : expected_(std::move(expected)) {}

    bool fill_mask(std::vector<uint32_t>& mask) override {
        mask.assign(1, 0u);
        if (accepted.size() >= expected_.size()) throw std::logic_error("sampled past the expected sequence");
        mask[0] = 1u << expected_[accepted.size()];
        return true;
    }

    void accept(int token) override { accepted.push_back(token); }
    std::vector<int> accepted;

private:
    std::vector<int> expected_;
};

void check_draft_rows() {
    constexpr int vocab = 8;
    constexpr int eos = 5;
    sample_probe model;
    buffer<bf16> initial(vocab);
    for (int i = 0; i < vocab; ++i) initial[i] = 0.0f;
    chat_meta_info_t setup;
    model.sample(initial, setup, vocab, eos);

    std::vector<bf16> rows(4 * vocab, 0.0f);
    for (int i = 0; i < 4; ++i) rows[i * vocab + 7] = 10.0f;
    chat_meta_info_t meta;
    auto sequence = std::make_shared<sequence_constraint>(std::vector<int>{1, 2, 3, 4});
    meta.constraint = sequence;
    meta.logprobs_top_n = 2;
    const std::vector<int> drafts{1, 2, 3};
    const auto full = model.draft(rows, vocab, drafts, meta);
    if (full != std::vector<int>{1, 2, 3, 4} || sequence->accepted != full ||
        meta.logprobs.size() != full.size() || meta.logprobs[0].token_id != 1 ||
        meta.logprobs.back().token_id != 4) {
        std::printf("FAIL: draft rows did not advance the constraint through the bonus token\n");
        failures++;
    }

    model.use_sampling(vocab, eos);
    sequence = std::make_shared<sequence_constraint>(std::vector<int>{1, 4});
    meta.constraint = sequence;
    const auto mismatch = model.draft(rows, vocab, drafts, meta);
    if (mismatch != std::vector<int>{1, 4} || sequence->accepted != mismatch) {
        std::printf("FAIL: mismatch sampled or accepted an extra draft row\n");
        failures++;
    }

    model.sample(initial, setup, vocab, eos);
    meta.logprobs_top_n = -1;
    // EOS becomes legal inside the batch, not only after the next cycle.
    for (int i = 0; i < 4; ++i) {
        rows[i * vocab + 7] = 0.0f;
        rows[i * vocab + eos] = 10.0f;
        rows[i * vocab + 1] = 5.0f;
    }
    auto allowed = std::make_shared<set_constraint>(vocab, std::vector<int>{1, eos});
    meta.constraint = allowed;
    meta.generated_tokens = 0;
    meta.min_tokens = 2;
    const auto stopped = model.draft(rows, vocab, std::vector<int>{1, 1, 1}, meta);
    if (stopped != std::vector<int>{1, 1, eos} || allowed->accepted != stopped) {
        std::printf("FAIL: draft rows did not respect min_tokens or stop at EOS\n");
        failures++;
    }

    meta.ignore_eos = true;
    meta.min_tokens = 0;
    meta.constraint = std::make_shared<eos_only_constraint>(vocab, eos);
    const auto ignored = model.draft(rows, vocab, std::vector<int>{1}, meta);
    if (ignored != std::vector<int>{1, 1} || meta.constraint != nullptr) {
        std::printf("FAIL: draft rows did not drop an EOS-only constraint under ignore_eos\n");
        failures++;
    }

    // A drafted stop token that is also sampled ends the batch: no row after it is sampled or accepted.
    meta.ignore_eos = false;
    auto at_eos = std::make_shared<set_constraint>(vocab, std::vector<int>{1, eos});
    meta.constraint = at_eos;
    const auto drafted_eos = model.draft(rows, vocab, std::vector<int>{eos, 1, 1}, meta);
    if (drafted_eos != std::vector<int>{eos} || at_eos->accepted != drafted_eos) {
        std::printf("FAIL: draft rows went on past a drafted stop token\n");
        failures++;
    }
}

void check_gemma_tool_draft() {
    using json = nlohmann::ordered_json;
    json vocab_json = json::object();
    for (int c = 1; c < 126; ++c) vocab_json[std::string(1, static_cast<char>(c))] = c;
    vocab_json["<|tool_call>"] = 126;
    vocab_json["<tool_call|>"] = 127;
    json tokenizer = {{"model", {{"type", "BPE"}, {"vocab", vocab_json}}},
                      {"decoder", {{"type", "Fuse"}}},
                      {"added_tokens", json::array({
                          {{"id", 126}, {"content", "<|tool_call>"}},
                          {{"id", 127}, {"content", "<tool_call|>"}}
                      })}};
    const auto path = std::filesystem::temp_directory_path() /
        ("flm_draft_tokenizer_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    struct cleanup {
        std::filesystem::path path;
        ~cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup_file{path};
    std::ofstream file(path);
    file << tokenizer.dump();
    file.close();
    if (!file) {
        throw std::runtime_error("could not write draft test tokenizer");
    }

    const auto format = chat_format_make(chat_format_kind::GEMMA4, true);
    chat_vocab vocab;
    vocab.size = 128;
    vocab.tokenizer_json = path.string();
    chat_grammar_engine grammar(vocab, format);
    json tools = json::array({{{"type", "function"}, {"function",
        {{"name", "ping"}, {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}});
    chat_constraint_request request;
    request.tools = &tools;
    request.tool_choice = chat_tool_choice::FUNCTION;
    request.function_name = "ping";
    request.allow_reasoning = false;
    chat_meta_info_t meta;
    meta.constraint = grammar.make(format, request);
    if (!meta.constraint) throw std::runtime_error("tool grammar was not created");
    meta.constraint->start("");

    sample_probe model;
    buffer<bf16> initial(128);
    for (int i = 0; i < 128; ++i) initial[i] = 0.0f;
    chat_meta_info_t setup;
    model.sample(initial, setup, 128, 0);
    const std::string call = "<|tool_call>call:ping{}<tool_call|>";
    for (size_t pos = 0; pos < call.size();) {
        const size_t count = std::min<size_t>(8, call.size() - pos);
        std::vector<bf16> rows(count * 128, 0.0f);
        std::vector<int> drafts;
        for (size_t i = 0; i < count; ++i) {
            const int token = static_cast<unsigned char>(call[pos + i]);
            rows[i * 128 + token] = 10.0f;
            if (i + 1 < count) drafts.push_back(token);
        }
        if (pos == 0) rows['?'] = 20.0f; // illegal outside the required call
        const auto emitted = model.draft(rows, 128, drafts, meta);
        std::vector<int> expected;
        for (size_t i = 0; i < count; ++i) expected.push_back(static_cast<unsigned char>(call[pos + i]));
        if (emitted != expected) {
            std::printf("FAIL: Gemma tool grammar rejected or changed a verified call at byte %zu\n", pos);
            failures++;
            return;
        }
        meta.generated_tokens += static_cast<int>(count);
        pos += count;
    }

    chat_meta_info_t special_meta;
    special_meta.constraint = grammar.make(format, request);
    if (!special_meta.constraint) throw std::runtime_error("special-token tool grammar was not created");
    special_meta.constraint->start("");
    std::vector<int> special_call;
    special_call.push_back(126);
    for (unsigned char c : std::string("call:ping{}")) special_call.push_back(static_cast<int>(c));
    special_call.push_back(127);

    std::vector<bf16> special_rows(special_call.size() * 128, 0.0f);
    for (size_t i = 0; i < special_call.size(); ++i) {
        special_rows[i * 128 + special_call[i]] = 10.0f;
    }
    std::vector<int> special_drafts(special_call.begin(), special_call.end() - 1);
    const auto special_emitted = model.draft(special_rows, 128, special_drafts, special_meta);
    if (special_emitted != special_call) {
        std::printf("FAIL: Gemma tool grammar rejected or changed a call with special marker tokens\n");
        failures++;
    }
}

/// \brief _sample_row(): the EOS mask of a speculative verify row
void check_rows() {
    constexpr int kVocab = 64;
    constexpr int kEos = 5;
    // EOS is by far the most likely token; with top_k 20 the others still get drawn
    std::vector<float> logits(kVocab, -1.0f);
    logits[kEos] = 4.0f;
    for (int i = 0; i < 8; ++i) logits[static_cast<size_t>(20 + i)] = 0.5f;

    sample_probe model;
    model.use_sampling(kVocab, kEos);

    chat_meta_info_t meta;
    meta.logprobs_top_n = -1;
    meta.ignore_eos = true;
    for (int n = 0; n < 2000; ++n) {
        if (model.row(logits, meta, n % 8, false) == kEos) {
            std::printf("FAIL: ignore_eos: a sampled verify row gave EOS\n");
            failures++;
            break;
        }
    }

    // min_tokens 6 with 3 tokens generated: rows 0..2 of the batch are reply tokens 3..5, still masked; row 3 is
    // reply token 6, where EOS is allowed again
    meta.ignore_eos = false;
    meta.min_tokens = 6;
    meta.generated_tokens = 3;
    int eos_unmasked = 0;
    for (int n = 0; n < 2000; ++n) {
        const int ahead = n % 4;
        const int token = model.row(logits, meta, ahead, false);
        if (ahead < 3 && token == kEos) {
            std::printf("FAIL: min_tokens: row %d (reply token %d) gave EOS\n", ahead, 3 + ahead);
            failures++;
            break;
        }
        if (ahead == 3 && token == kEos) eos_unmasked++;
    }
    if (eos_unmasked < 250) {
        std::printf("FAIL: min_tokens: EOS taken %d of 500 times once allowed\n", eos_unmasked);
        failures++;
    }
    if (model.row(logits, meta, 2, true) == kEos || model.row(logits, meta, 3, true) != kEos) {
        std::printf("FAIL: min_tokens: greedy rows do not count the batch's earlier rows\n");
        failures++;
    }

    // ignore_eos and a grammar that only allows EOS: the row drops the grammar, as _sample() does
    meta.min_tokens = 0;
    meta.generated_tokens = 0;
    meta.ignore_eos = true;
    meta.constraint = std::make_shared<eos_only_constraint>(kVocab, kEos);
    if (model.row(logits, meta, 0, false) == kEos || meta.constraint != nullptr) {
        std::printf("FAIL: ignore_eos: an EOS-only grammar was not dropped on a verify row\n");
        failures++;
    }

    // NaN logits on a greedy row: the first allowed token, reported to the constraint, as in _sample()
    meta.ignore_eos = false;
    auto allowed = std::make_shared<set_constraint>(kVocab, std::vector<int>{9, 12});
    meta.constraint = allowed;
    std::vector<float> nan_row(kVocab, std::numeric_limits<float>::quiet_NaN());
    const int token = model.row(nan_row, meta, 0, true);
    if (token != 9 || allowed->accepted != std::vector<int>{9}) {
        std::printf("FAIL: NaN greedy row gave %d, expected the first allowed token 9\n", token);
        failures++;
    }
}

/// \brief Which tokens come out when a thinking budget runs out; the closing text is tokens 6 and 7
void check_thinking_budget() {
    constexpr int kVocab = 16;
    constexpr int kEos = 5;
    constexpr int kText = 1;
    const std::vector<int> close{6, 7};
    sample_probe model;
    model.use_sampling(kVocab, kEos);
    std::vector<float> logits(kVocab, -40.0f);
    logits[kText] = 40.0f;
    const auto reply = [&](chat_meta_info_t& meta, int count) {
        std::vector<int> tokens;
        for (int i = 0; i < count; ++i) tokens.push_back(model.row(logits, meta, i, i % 2 == 0));
        return tokens;
    };
    const auto check = [](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: thinking budget: %s\n", what);
            failures++;
        }
    };

    chat_meta_info_t meta;
    meta.thinking.start(2, close);
    check(reply(meta, 6) == std::vector<int>{kText, kText, 6, 7, kText, kText} && meta.thinking.used() == 2,
          "the closing text did not come exactly once, after the second token");
    chat_meta_info_t unlimited;
    unlimited.thinking.start(0, close);
    check(reply(unlimited, 4) == std::vector<int>(4, kText), "a reply without a budget was cut off");

    // if the grammar forbids the closing text, the grammar wins
    chat_meta_info_t call;
    auto grammar = std::make_shared<set_constraint>(kVocab, std::vector<int>{kText});
    call.constraint = grammar;
    call.thinking.start(2, close);
    check(reply(call, 4) == std::vector<int>(4, kText), "the closing text broke the grammar");
    call.constraint = std::make_shared<set_constraint>(kVocab, std::vector<int>{kText, 6, 7});
    check(reply(call, 3) == std::vector<int>{6, 7, kText}, "the closing text did not come when the grammar allowed it");

    // plain decoding: forced tokens are in the output and the logprobs, like any other token
    chat_meta_info_t plain;
    plain.logprobs_top_n = 0;
    plain.thinking.start(1, close);
    buffer<bf16> row(static_cast<size_t>(kVocab));
    for (int i = 0; i < kVocab; ++i) row[static_cast<size_t>(i)] = i == kText ? 10.0f : 0.0f;
    std::vector<int> tokens;
    for (int i = 0; i < 4; ++i) tokens.push_back(model.sample(row, plain, kVocab, kEos));
    check(tokens == std::vector<int>{kText, 6, 7, kText} && plain.logprobs.size() == 4 && plain.logprobs[1].token_id == 6,
          "_sample() did not end the reasoning, or left the closing text out of the logprobs");

    // only a turn that starts in a reasoning block is limited, and only if the model has a closing text
    const auto started = [&](int budget, const std::string& tail) {
        chat_meta_info_t turn;
        turn.thinking_budget = budget;
        model.begin_turn(turn, tail);
        return reply(turn, 5) == std::vector<int>{kText, kText, 6, 7, kText};
    };
    check(started(2, "<think>") && started(2, "<think>so far"), "a turn that starts in reasoning was not limited");
    check(!started(2, "<think></think>") && !started(2, "The answer") && !started(0, "<think>"),
          "a turn without reasoning or a budget was limited");
    model.close.clear();
    check(!started(2, "<think>"), "a model without a closing text was limited");
}

/// \brief A tool argument may mention <think>, whether or not the budget ran out before the call
void check_thinking_budget_tool_call() {
    using json = nlohmann::ordered_json;
    constexpr int kVocab = 131;
    constexpr int kEos = 130;
    const std::vector<std::string> markers{"<think>", "</think>", "<tool_call>", "</tool_call>"};   // ids from 126
    json vocab_json = json::object();
    for (int c = 1; c < 126; ++c) vocab_json[std::string(1, static_cast<char>(c))] = c;
    json added = json::array();
    for (size_t i = 0; i < markers.size(); ++i) {
        vocab_json[markers[i]] = 126 + i;
        added.push_back({{"id", 126 + i}, {"content", markers[i]}});
    }
    vocab_json["<eos>"] = kEos;
    json tokenizer = {{"model", {{"type", "BPE"}, {"vocab", vocab_json}}},
                      {"decoder", {{"type", "Fuse"}}},
                      {"added_tokens", added}};
    const auto path = std::filesystem::temp_directory_path() /
        ("flm_budget_tokenizer_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    struct cleanup {
        std::filesystem::path path;
        ~cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup_file{path};
    std::ofstream file(path);
    file << tokenizer.dump();
    file.close();
    if (!file) {
        throw std::runtime_error("could not write budget test tokenizer");
    }

    const auto format = chat_format_make(chat_format_kind::QWEN_XML, true);
    chat_vocab vocab;
    vocab.size = kVocab;
    vocab.tokenizer_json = path.string();
    vocab.stop_tokens = {kEos};
    vocab.encode = [&markers](const std::string& text) {
        std::vector<int> ids;
        for (size_t pos = 0; pos < text.size();) {
            size_t marker = 0;
            while (marker < markers.size() && text.compare(pos, markers[marker].size(), markers[marker]) != 0) marker++;
            const bool found = marker < markers.size();
            ids.push_back(found ? 126 + static_cast<int>(marker) : static_cast<unsigned char>(text[pos]));
            pos += found ? markers[marker].size() : 1;
        }
        return ids;
    };
    json tools = json::parse(R"([{"type":"function","function":{"name":"write","parameters":
        {"type":"object","properties":{"content":{"type":"string"}},"required":["content"]}}}])");
    chat_constraint_request request;
    request.tools = &tools;
    request.tool_choice = chat_tool_choice::AUTO;
    request.allow_reasoning = true;
    chat_grammar_engine grammar(vocab, format);

    const std::vector<int> close = vocab.encode("STOP</think>");
    const std::vector<int> call = vocab.encode("\n\n<tool_call>\n<function=write>\n<parameter=content>\n"
                                               "a <think> tag, then more text\n</parameter>\n</function>\n</tool_call>");
    for (const int budget : {2, 12}) {
        chat_meta_info_t meta;
        meta.constraint = grammar.make(format, request);
        if (!meta.constraint) throw std::runtime_error("budget tool grammar was not created");
        meta.constraint->start("<think>");
        meta.thinking.start(budget, close);
        // the model reasons for two tokens, so with a budget of 12 it ends the reasoning itself
        std::vector<int> expected = vocab.encode("ab");
        const std::vector<int> end = budget == 2 ? close : vocab.encode("</think>");
        expected.insert(expected.end(), end.begin(), end.end());
        expected.insert(expected.end(), call.begin(), call.end());
        sample_probe model;
        std::vector<int> tokens;
        for (const int wanted : expected) {
            buffer<bf16> row(static_cast<size_t>(kVocab));
            for (int i = 0; i < kVocab; ++i) row[static_cast<size_t>(i)] = i == wanted ? 10.0f : 0.0f;
            tokens.push_back(model.sample(row, meta, kVocab, kEos));
        }
        if (tokens != expected) {
            std::printf("FAIL: thinking budget %d: the closing text was written into a tool argument\n", budget);
            failures++;
        }
    }
}

}  // namespace

int main() {
    constexpr int kVocab = 8;
    constexpr int kEos = 3;
    constexpr int kPreferred = 5;

    sample_probe model;
    buffer<bf16> logits(static_cast<size_t>(kVocab));
    for (int i = 0; i < kVocab; ++i) {
        logits[static_cast<size_t>(i)] = 0.0f;
    }
    // EOS is the raw argmax. Once it is masked, kPreferred is the winner.
    logits[static_cast<size_t>(kEos)] = 5.0f;
    logits[static_cast<size_t>(kPreferred)] = 2.0f;

    chat_meta_info_t meta;
    meta.ignore_eos = true;
    meta.min_tokens = 0;
    meta.generated_tokens = 0;
    meta.logprobs_top_n = -1;
    meta.constraint = std::make_shared<eos_only_constraint>(kVocab, kEos);

    const int token = model.sample(logits, meta, kVocab, kEos);
    if (token == kEos) {
        std::printf("FAIL: ignore_eos sampled EOS %d\n", token);
        failures++;
    }
    if (token != kPreferred) {
        std::printf("FAIL: sampled %d, expected non-EOS token %d\n", token, kPreferred);
        failures++;
    }
    if (meta.constraint != nullptr) {
        std::printf("FAIL: constraint was kept after an EOS-only grammar\n");
        failures++;
    }

    check_rows();
    check_draft_rows();
    check_gemma_tool_draft();
    check_thinking_budget();
    check_thinking_budget_tool_call();

    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
