#include "snapmetal/dag_parser.hpp"

#include <cctype>
#include <cstdlib>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace snapmetal::compiler {
namespace {

class Cursor {
public:
    explicit Cursor(const std::string& src) : src_(src) {}

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (std::isspace(static_cast<unsigned char>(c))) {
                ++pos_;
                continue;
            }
            if (c == '/' && pos_ + 1u < src_.size()) {
                if (src_[pos_ + 1u] == '/') {
                    pos_ += 2u;
                    while (pos_ < src_.size() && src_[pos_] != '\n') ++pos_;
                    continue;
                }
                if (src_[pos_ + 1u] == '*') {
                    pos_ += 2u;
                    while (pos_ + 1u < src_.size() &&
                           !(src_[pos_] == '*' && src_[pos_ + 1u] == '/')) {
                        ++pos_;
                    }
                    if (pos_ + 1u < src_.size()) pos_ += 2u;
                    continue;
                }
            }
            break;
        }
    }

    bool eof() {
        skip_ws();
        return pos_ >= src_.size();
    }

    char peek() {
        skip_ws();
        return (pos_ < src_.size()) ? src_[pos_] : '\0';
    }

    bool consume_char(char ch) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_ident(std::string* out) {
        skip_ws();
        if (pos_ >= src_.size()) return false;
        const auto is_id_char = [](unsigned char c) {
            return std::isalnum(c) != 0 || c == '_' || c == '$' || c == '.';
        };
        const size_t start = pos_;
        while (pos_ < src_.size() && is_id_char(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
        if (pos_ == start) return false;
        *out = src_.substr(start, pos_ - start);
        return true;
    }

    bool parse_paren_token(std::string* out) {
        if (!consume_char('(')) return false;
        skip_ws();
        int depth = 1;
        const size_t start = pos_;
        while (pos_ < src_.size() && depth > 0) {
            if (src_[pos_] == '(') ++depth;
            else if (src_[pos_] == ')') {
                --depth;
                if (depth == 0) break;
            }
            ++pos_;
        }
        if (depth != 0) return false;
        size_t end = pos_;
        while (end > start && std::isspace(static_cast<unsigned char>(src_[end - 1u]))) --end;
        *out = src_.substr(start, end - start);
        ++pos_; // consume ')'
        return !out->empty();
    }

private:
    const std::string& src_;
    size_t pos_ = 0u;
};

struct RawRef {
    enum class Kind { Input, Node } kind = Kind::Input;
    uint32_t input_index = 0u;
    std::string node_id;
};

struct RawNodeDef {
    std::string id;
    bool is_output = false;
    bool has_func = false;
    std::string func_name;
    std::vector<RawRef> args;
};

bool parse_ref_expr(Cursor& c, const std::string& head, RawRef* out, std::string* err) {
    std::string inner;
    if (!c.parse_paren_token(&inner)) {
        if (err) *err = "expected '(...)' after " + head;
        return false;
    }
    if (head == "INPUT") {
        char* endp = nullptr;
        const unsigned long val = std::strtoul(inner.c_str(), &endp, 10);
        if (!endp || *endp != '\0' || val > 0xffffu) {
            if (err) *err = "invalid INPUT index '" + inner + "'";
            return false;
        }
        out->kind = RawRef::Kind::Input;
        out->input_index = static_cast<uint32_t>(val);
        return true;
    }
    if (head == "NODE" || head == "OUTPUT") {
        out->kind = RawRef::Kind::Node;
        out->node_id = std::move(inner);
        return true;
    }
    if (err) *err = "unexpected DAG operand kind '" + head + "'";
    return false;
}

} // namespace

bool parse_mtl_dag_source(const std::string& source,
                          std::vector<ParsedDagFunction>* out_graphs,
                          std::string* out_error) {
    if (!out_graphs) {
        if (out_error) *out_error = "null output vector";
        return false;
    }
    out_graphs->clear();

    Cursor c(source);
    std::string hdr;
    if (!c.parse_ident(&hdr) || hdr != "DAGS" || !c.consume_char('{')) {
        if (out_error) *out_error = "DAG source must begin with 'DAGS {'";
        return false;
    }

    while (!c.eof() && c.peek() != '}') {
        std::string graph_name;
        if (!c.parse_ident(&graph_name) || !c.consume_char('{')) {
            if (out_error) *out_error = "expected graph name and '{' inside DAGS";
            return false;
        }

        bool always_inline = false;
        std::vector<RawNodeDef> defs;
        std::unordered_map<std::string, size_t> def_by_id;

        while (!c.eof() && c.peek() != '}') {
            std::string kw;
            if (!c.parse_ident(&kw)) {
                if (out_error) *out_error = "expected DAG statement in '" + graph_name + "'";
                return false;
            }
            if (kw == "ALWAYS_INLINE") {
                always_inline = true;
                if (!c.consume_char(';')) {
                    if (out_error) *out_error = "expected ';' after ALWAYS_INLINE";
                    return false;
                }
                continue;
            }
            if (kw != "NODE" && kw != "OUTPUT") {
                // Skip unknown flag/directive statements terminated by ';' cleanly.
                if (c.peek() == ';') {
                    c.consume_char(';');
                    continue;
                }
                if (out_error) *out_error = "unexpected DAG statement '" + kw + "' in '" + graph_name + "'";
                return false;
            }

            RawNodeDef def{};
            def.is_output = (kw == "OUTPUT");
            if (!c.parse_paren_token(&def.id)) {
                if (out_error) *out_error = "expected node identifier in '" + graph_name + "'";
                return false;
            }
            if (!c.consume_char(':')) {
                if (out_error) *out_error = "expected ':' after node '" + def.id + "'";
                return false;
            }

            bool first = true;
            while (!c.eof() && c.peek() != ';') {
                if (!first) {
                    if (!c.consume_char(',')) {
                        if (out_error) *out_error = "expected ',' or ';' in node '" + def.id + "'";
                        return false;
                    }
                    if (c.peek() == ';') break;
                }
                first = false;

                std::string tok;
                if (!c.parse_ident(&tok)) {
                    if (out_error) *out_error = "expected rhs item in node '" + def.id + "'";
                    return false;
                }
                if (tok == "FUNCTION") {
                    if (def.has_func) {
                        if (out_error) *out_error = "duplicate FUNCTION() in node '" + def.id + "'";
                        return false;
                    }
                    if (!c.parse_paren_token(&def.func_name)) {
                        if (out_error) *out_error = "expected function name in node '" + def.id + "'";
                        return false;
                    }
                    def.has_func = true;
                } else {
                    RawRef ref{};
                    if (!parse_ref_expr(c, tok, &ref, out_error)) return false;
                    def.args.push_back(std::move(ref));
                }
            }
            if (!c.consume_char(';')) {
                if (out_error) *out_error = "expected ';' at end of node '" + def.id + "'";
                return false;
            }
            if (!def.has_func && def.args.size() != 1u) {
                if (out_error) *out_error = "node '" + def.id + "' has neither FUNCTION() nor alias operand";
                return false;
            }
            def_by_id[def.id] = defs.size();
            defs.push_back(std::move(def));
        }

        if (!c.consume_char('}')) {
            if (out_error) *out_error = "unterminated graph block '" + graph_name + "'";
            return false;
        }
        if (defs.empty()) {
            if (out_error) *out_error = "empty DAG graph '" + graph_name + "'";
            return false;
        }

        // Choose terminal OUTPUT node (or fallback to last defined node).
        std::unordered_set<std::string> referenced_ids;
        for (const auto& d : defs) {
            for (const auto& a : d.args) {
                if (a.kind == RawRef::Kind::Node) referenced_ids.insert(a.node_id);
            }
        }
        const std::string* root_id = nullptr;
        for (auto it = defs.rbegin(); it != defs.rend(); ++it) {
            if (it->is_output && referenced_ids.count(it->id) == 0u) {
                root_id = &it->id;
                break;
            }
        }
        if (!root_id) {
            for (auto it = defs.rbegin(); it != defs.rend(); ++it) {
                if (it->is_output) {
                    root_id = &it->id;
                    break;
                }
            }
        }
        if (!root_id) root_id = &defs.back().id;

        ParsedDagFunction pg{};
        pg.name = std::move(graph_name);
        pg.always_inline = always_inline;

        std::unordered_map<std::string, uint32_t> lowered_memo;
        std::unordered_set<std::string> visiting;
        std::function<bool(const RawRef&, uint32_t, uint32_t*)> lower_ref;
        std::function<bool(const std::string&, uint32_t, uint32_t*)> lower_id;

        lower_ref = [&](const RawRef& ref, uint32_t depth, uint32_t* out_idx) -> bool {
            if (depth > 64u) {
                if (out_error) *out_error = "DAG depth limit exceeded in '" + pg.name + "'";
                return false;
            }
            if (ref.kind == RawRef::Kind::Input) {
                const uint32_t idx = static_cast<uint32_t>(pg.nodes.size());
                StitchGraphNodeSpec spec{};
                spec.is_input = true;
                spec.input_index = ref.input_index;
                pg.nodes.push_back(std::move(spec));
                *out_idx = idx;
                return true;
            }
            return lower_id(ref.node_id, depth + 1u, out_idx);
        };

        lower_id = [&](const std::string& id, uint32_t depth, uint32_t* out_idx) -> bool {
            if (depth > 64u) {
                if (out_error) *out_error = "DAG depth limit exceeded in '" + pg.name + "'";
                return false;
            }
            if (auto mit = lowered_memo.find(id); mit != lowered_memo.end()) {
                *out_idx = mit->second;
                return true;
            }
            if (visiting.count(id) != 0u) {
                if (out_error) *out_error = "cycle at node '" + id + "' in '" + pg.name + "'";
                return false;
            }
            auto dit = def_by_id.find(id);
            if (dit == def_by_id.end()) {
                if (out_error) *out_error = "undefined node '" + id + "' in '" + pg.name + "'";
                return false;
            }
            visiting.insert(id);
            const RawNodeDef& def = defs[dit->second];
            uint32_t idx = 0u;
            if (!def.has_func) {
                if (!lower_ref(def.args[0], depth + 1u, &idx)) return false;
            } else {
                std::vector<uint32_t> arg_indices;
                arg_indices.reserve(def.args.size());
                for (const auto& a : def.args) {
                    uint32_t a_idx = 0u;
                    if (!lower_ref(a, depth + 1u, &a_idx)) return false;
                    arg_indices.push_back(a_idx);
                }
                idx = static_cast<uint32_t>(pg.nodes.size());
                StitchGraphNodeSpec spec{};
                spec.is_input = false;
                spec.func_name = def.func_name;
                spec.arg_nodes = std::move(arg_indices);
                pg.nodes.push_back(std::move(spec));
            }
            visiting.erase(id);
            lowered_memo[id] = idx;
            *out_idx = idx;
            return true;
        };

        if (!lower_id(*root_id, 0u, &pg.root)) return false;
        out_graphs->push_back(std::move(pg));
    }

    if (!c.consume_char('}')) {
        if (out_error) *out_error = "unterminated 'DAGS {' block";
        return false;
    }
    if (out_graphs->empty()) {
        if (out_error) *out_error = "DAGS block contained no graphs";
        return false;
    }
    return true;
}

} // namespace snapmetal::compiler
