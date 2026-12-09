/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/toggle/registry.hpp>
#include <solvcon/toggle/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif // _WIN32

namespace solvcon
{

char const * toggle_type_name(ToggleType type)
{
    switch (type)
    {
    case ToggleType::Bool:
        return "bool";
    case ToggleType::Int:
        return "int";
    case ToggleType::Real:
        return "real";
    case ToggleType::String:
        return "string";
    case ToggleType::Choice:
        return "choice";
    }
    return "unknown";
}

char const * toggle_mode_name(ToggleMode mode)
{
    switch (mode)
    {
    case ToggleMode::Live:
        return "live";
    case ToggleMode::Latched:
        return "latched";
    case ToggleMode::Lookup:
        return "lookup";
    }
    return "unknown";
}

char const * toggle_layer_name(ToggleLayer layer)
{
    switch (layer)
    {
    case ToggleLayer::Default:
        return "default";
    case ToggleLayer::User:
        return "user";
    case ToggleLayer::Session:
        return "session";
    case ToggleLayer::Runtime:
        return "runtime";
    case ToggleLayer::Test:
        return "test";
    }
    return "unknown";
}

char const * toggle_category_name(ToggleCategory category)
{
    switch (category)
    {
    case ToggleCategory::Release:
        return "release";
    case ToggleCategory::Ops:
        return "ops";
    case ToggleCategory::Experiment:
        return "experiment";
    case ToggleCategory::Preference:
        return "preference";
    case ToggleCategory::Debug:
        return "debug";
    }
    return "unknown";
}

static std::string value_text(bool v) { return v ? "true" : "false"; }
static std::string value_text(int64_t v) { return std::to_string(v); }
static std::string value_text(double v) { return std::format("{}", v); }
static std::string value_text(std::string const & v) { return v; }

std::string toggle_value_text(ToggleValue const & value)
{
    return std::visit([](auto const & v)
                      { return value_text(v); },
                      value);
}

void ToggleWatch::reset()
{
    if (m_id == 0)
    {
        return;
    }
    if (std::shared_ptr<detail::ToggleRegistryObservers> const obs = m_observers.lock())
    {
        std::scoped_lock const guard(obs->mutex);
        auto it = obs->map.find(m_pattern);
        if (it != obs->map.end())
        {
            std::erase_if(it->second, [this](auto const & pr)
                          { return pr.first == m_id; });
            if (it->second.empty())
            {
                obs->map.erase(it);
            }
        }
    }
    m_observers.reset();
    m_id = 0;
}

static bool is_lower_alpha(char c) { return c >= 'a' && c <= 'z'; }
static bool is_digit(char c) { return c >= '0' && c <= '9'; }

static std::optional<ToggleValue> json_to_value(JsonValue const & json)
{
    if (json.is_bool())
    {
        return ToggleValue(json.as_bool());
    }
    if (json.is_int())
    {
        return ToggleValue(json.as_int());
    }
    if (json.is_real())
    {
        return ToggleValue(json.as_real());
    }
    if (json.is_string())
    {
        return ToggleValue(json.as_string());
    }
    return std::nullopt;
}

static JsonValue value_to_json(ToggleValue const & value)
{
    return std::visit([](auto const & v)
                      { return JsonValue(v); },
                      value);
}

static std::string read_file(std::string const & path, bool & exists)
{
    std::ifstream stream(path, std::ios::binary); // NOLINT(misc-const-correctness)
    exists = stream.good();
    if (!exists)
    {
        return {};
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

static std::string getenv_string(char const * name)
{
#ifdef _WIN32
    // MSVC rejects std::getenv as unsafe (C4996), which /WX makes an error.
    char * value = nullptr;
    size_t size = 0;
    if (_dupenv_s(&value, &size, name) != 0 || value == nullptr)
    {
        return {};
    }
    std::string out(value);
    std::free(value);
    return out;
#else // _WIN32
    // NOLINTNEXTLINE(concurrency-mt-unsafe) Read once at startup, never written by solvcon.
    char const * value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
#endif // _WIN32
}

namespace
{

/**
 * Advisory lock on a sibling lock file, held for one save. On a file system
 * without working locks the open or the lock fails and the save proceeds;
 * the remaining race is two saves in the same instant.
 */
class FileLock
{

public:

    // Windows takes no lock, so the path goes unused there.
    explicit FileLock([[maybe_unused]] std::string const & path)
#ifndef _WIN32
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,hicpp-vararg)
        : m_fd(::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644))
#endif // _WIN32
    {
#ifndef _WIN32
        if (m_fd >= 0)
        {
            ::flock(m_fd, LOCK_EX);
        }
#endif // _WIN32
    }
    FileLock(FileLock const &) = delete;
    FileLock(FileLock &&) = delete;
    FileLock & operator=(FileLock const &) = delete;
    FileLock & operator=(FileLock &&) = delete;
    ~FileLock()
    {
#ifndef _WIN32
        if (m_fd >= 0)
        {
            ::flock(m_fd, LOCK_UN);
            ::close(m_fd);
        }
#endif // _WIN32
    }

private:

    int m_fd = -1;

}; /* end class FileLock */

} /* end namespace */

ToggleRegistry & ToggleRegistry::instance()
{
    static ToggleRegistry o;
    return o;
}

bool ToggleRegistry::valid_key(std::string const & key)
{
    // ^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$
    bool segment_start = true;
    for (char const c : key)
    {
        if (segment_start)
        {
            if (!is_lower_alpha(c))
            {
                return false;
            }
            segment_start = false;
        }
        else if (c == '.')
        {
            segment_start = true;
        }
        else if (!is_lower_alpha(c) && !is_digit(c) && c != '_')
        {
            return false;
        }
    }
    return !key.empty() && !segment_start;
}

void ToggleRegistry::check_spec(ToggleSpec const & spec)
{
    auto fail = [&spec](std::string const & why)
    {
        throw std::invalid_argument(std::format("ToggleRegistry::declare: key \"{}\": {}", spec.key, why));
    };
    if (!valid_key(spec.key))
    {
        fail("does not match the key grammar");
    }
    if (spec.doc.empty() || spec.owner.empty())
    {
        fail("doc and owner are required");
    }
    if (spec.type == ToggleType::Choice)
    {
        if (spec.choices.empty())
        {
            fail("a choice needs at least one name");
        }
        std::set<std::string> const names(spec.choices.begin(), spec.choices.end());
        if (names.size() != spec.choices.size())
        {
            fail("choice names must be unique");
        }
    }
    if (spec.mode == ToggleMode::Live && spec.type == ToggleType::String)
    {
        fail("a string cannot be live; use lookup or latched");
    }
    if (spec.min_value && spec.max_value && *spec.min_value > *spec.max_value)
    {
        fail("the minimum exceeds the maximum");
    }
    if ((spec.layers & toggle_layer_bit(ToggleLayer::Default)) == 0)
    {
        fail("the default layer cannot be excluded");
    }
    ToggleValue value = spec.default_value;
    if (std::optional<std::string> const err = coerce(spec, value, false))
    {
        fail("invalid default: " + *err);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity) One flat switch per type.
std::optional<std::string> ToggleRegistry::coerce(ToggleSpec const & spec, ToggleValue & value, bool from_text)
{
    if (from_text)
    {
        std::string const & text = std::get<std::string>(value);
        switch (spec.type)
        {
        case ToggleType::Bool:
        {
            std::string lower = text;
            std::ranges::transform(lower, lower.begin(), [](unsigned char c)
                                   { return static_cast<char>(std::tolower(c)); });
            if (lower == "true" || lower == "1" || lower == "yes" || lower == "on")
            {
                value = true;
            }
            else if (lower == "false" || lower == "0" || lower == "no" || lower == "off")
            {
                value = false;
            }
            else
            {
                return std::format("\"{}\" is not a bool", text);
            }
            break;
        }
        case ToggleType::Int:
        {
            int64_t iv = 0;
            auto const [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), iv);
            if (ec != std::errc() || ptr != text.data() + text.size())
            {
                return std::format("\"{}\" is not an integer", text);
            }
            value = iv;
            break;
        }
        case ToggleType::Real:
        {
            double dv = 0.0;
            auto const [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), dv);
            if (ec != std::errc() || ptr != text.data() + text.size())
            {
                return std::format("\"{}\" is not a real number", text);
            }
            value = dv;
            break;
        }
        case ToggleType::String:
        case ToggleType::Choice:
            break;
        }
    }

    switch (spec.type)
    {
    case ToggleType::Bool:
        if (!std::holds_alternative<bool>(value))
        {
            return "expected a bool";
        }
        break;
    case ToggleType::Int:
    {
        if (!std::holds_alternative<int64_t>(value))
        {
            return "expected an integer";
        }
        auto const iv = static_cast<double>(std::get<int64_t>(value));
        if ((spec.min_value && iv < *spec.min_value) || (spec.max_value && iv > *spec.max_value))
        {
            return std::format("{} is out of range", std::get<int64_t>(value));
        }
        break;
    }
    case ToggleType::Real:
    {
        if (std::holds_alternative<int64_t>(value))
        {
            value = static_cast<double>(std::get<int64_t>(value));
        }
        if (!std::holds_alternative<double>(value))
        {
            return "expected a real number";
        }
        double const dv = std::get<double>(value);
        if (!std::isfinite(dv))
        {
            return "expected a finite number";
        }
        if ((spec.min_value && dv < *spec.min_value) || (spec.max_value && dv > *spec.max_value))
        {
            return std::format("{} is out of range", dv);
        }
        break;
    }
    case ToggleType::String:
        if (!std::holds_alternative<std::string>(value))
        {
            return "expected a string";
        }
        break;
    case ToggleType::Choice:
        if (!std::holds_alternative<std::string>(value))
        {
            return "expected a choice name";
        }
        if (std::ranges::find(spec.choices, std::get<std::string>(value)) == spec.choices.end())
        {
            return std::format("\"{}\" is not one of the choices", std::get<std::string>(value));
        }
        break;
    }
    return std::nullopt;
}

void ToggleRegistry::check_namespace_locked(std::string const & key) const
{
    for (size_t pos = key.find('.'); pos != std::string::npos; pos = key.find('.', pos + 1))
    {
        if (m_entries.contains(key.substr(0, pos)))
        {
            throw std::invalid_argument(std::format(
                R"(ToggleRegistry::declare: key "{}" is under the leaf "{}")", key, key.substr(0, pos)));
        }
    }
    std::string const prefix = key + ".";
    auto const it = m_entries.lower_bound(prefix);
    if (it != m_entries.end() && it->first.starts_with(prefix))
    {
        throw std::invalid_argument(std::format(
            R"(ToggleRegistry::declare: key "{}" is the namespace of "{}")", key, it->first));
    }
    if (m_families.contains(prefix))
    {
        throw std::invalid_argument(std::format(
            "ToggleRegistry::declare: key \"{}\" is the namespace of a family", key));
    }
}

void ToggleRegistry::declare(ToggleSpec spec)
{
    std::scoped_lock const guard(m_mutex);
    declare_locked(std::move(spec));
}

void ToggleRegistry::declare_locked(ToggleSpec spec)
{
    check_spec(spec);
    if (spec.type == ToggleType::Real && std::holds_alternative<int64_t>(spec.default_value))
    {
        spec.default_value = static_cast<double>(std::get<int64_t>(spec.default_value));
    }

    auto const existing = m_entries.find(spec.key);
    if (existing != m_entries.end())
    {
        ToggleSpec const & old = existing->second.spec;
        if (old.type != spec.type || old.default_value != spec.default_value || old.mode != spec.mode || old.choices != spec.choices || old.min_value != spec.min_value || old.max_value != spec.max_value || old.layers != spec.layers || old.category != spec.category || old.expires != spec.expires || old.gui_only != spec.gui_only)
        {
            throw std::invalid_argument(std::format(
                "ToggleRegistry::declare: key \"{}\" is already declared differently", spec.key));
        }
        return;
    }
    check_namespace_locked(spec.key);

    std::string const key = spec.key;
    Entry & entry = m_entries[key];
    entry.spec = std::move(spec);
    entry.slots[0] = entry.spec.default_value;
    entry.sources[0] = "declaration";
    if (entry.spec.mode != ToggleMode::Lookup && entry.spec.type != ToggleType::String)
    {
        entry.reg = &m_registers.emplace_back(0);
    }

    auto const pending = m_pending.find(key);
    if (pending != m_pending.end())
    {
        for (size_t layer = 1; layer < TOGGLE_LAYER_COUNT; ++layer)
        {
            std::optional<PendingValue> const & pv = pending->second[layer];
            if (!pv)
            {
                continue;
            }
            ToggleValue value = pv->value;
            if ((entry.spec.layers & (1U << layer)) == 0)
            {
                warn_locked(key, pv->source, std::format("the {} layer may not set this key", toggle_layer_name(static_cast<ToggleLayer>(layer))));
            }
            else if (std::optional<std::string> const err = coerce(entry.spec, value, pv->from_text))
            {
                warn_locked(key, pv->source, *err);
            }
            else
            {
                entry.slots[layer] = std::move(value);
                entry.sources[layer] = pv->source;
            }
        }
        m_pending.erase(pending);
    }
    recompute_locked(entry);
    store_register(entry);
}

void ToggleRegistry::declare_family(std::string const & pattern, ToggleSpec spec)
{
    if (!pattern.ends_with(".*") || !valid_key(pattern.substr(0, pattern.size() - 2)))
    {
        throw std::invalid_argument(std::format("ToggleRegistry::declare_family: invalid pattern \"{}\"", pattern));
    }
    std::string const prefix = pattern.substr(0, pattern.size() - 1);
    spec.key = prefix + "x";
    check_spec(spec);

    std::scoped_lock const guard(m_mutex);
    if (m_entries.contains(prefix.substr(0, prefix.size() - 1)))
    {
        throw std::invalid_argument(std::format("ToggleRegistry::declare_family: \"{}\" is a leaf", prefix));
    }
    m_families[prefix] = std::move(spec);
    std::vector<std::string> members;
    for (auto const & [key, values] : m_pending)
    {
        if (key.starts_with(prefix))
        {
            members.push_back(key);
        }
    }
    for (std::string const & key : members)
    {
        declare_from_family_locked(key);
    }
}

ToggleSpec const * ToggleRegistry::family_locked(std::string const & key) const
{
    // The most specific family wins, so a nested family can narrow its parent.
    ToggleSpec const * found = nullptr;
    size_t length = 0;
    for (auto const & [prefix, tmpl] : m_families)
    {
        if (prefix.size() > length && key.starts_with(prefix) && key.size() > prefix.size() && valid_key(key))
        {
            found = &tmpl;
            length = prefix.size();
        }
    }
    return found;
}

bool ToggleRegistry::declare_from_family_locked(std::string const & key)
{
    ToggleSpec const * tmpl = family_locked(key);
    if (tmpl == nullptr)
    {
        return false;
    }
    ToggleSpec spec = *tmpl;
    spec.key = key;
    declare_locked(std::move(spec));
    return true;
}

void ToggleRegistry::retire(std::string const & old_key, std::string const & new_key, std::string const & until)
{
    std::scoped_lock const guard(m_mutex);
    m_retired[old_key] = Retired{.new_key = new_key, .until = until};
}

std::string ToggleRegistry::resolve_retired_locked(std::string const & key, bool strict)
{
    auto const it = m_retired.find(key);
    if (it == m_retired.end())
    {
        return key;
    }
    if (it->second.until < today())
    {
        std::string const message = std::format("the retired key was removed on {}; use \"{}\"", it->second.until, it->second.new_key);
        if (strict)
        {
            throw std::invalid_argument(std::format("key \"{}\": {}", key, message));
        }
        warn_locked(key, "", message);
        return {};
    }
    if (m_retired_warned.insert(key).second)
    {
        warn_locked(key, "", std::format("the key is retired; use \"{}\" (accepted until {})", it->second.new_key, it->second.until));
    }
    return it->second.new_key;
}

bool ToggleRegistry::declared(std::string const & key) const
{
    std::scoped_lock const guard(m_mutex);
    return m_entries.contains(key);
}

std::vector<std::string> ToggleRegistry::keys() const
{
    std::scoped_lock const guard(m_mutex);
    std::vector<std::string> out;
    out.reserve(m_entries.size());
    for (auto const & [key, entry] : m_entries)
    {
        out.push_back(key);
    }
    return out;
}

ToggleSpec ToggleRegistry::spec(std::string const & key) const
{
    std::scoped_lock const guard(m_mutex);
    return entry_locked(key).spec;
}

ToggleRegistry::Entry const & ToggleRegistry::entry_locked(std::string const & key) const
{
    auto const it = m_entries.find(key);
    if (it == m_entries.end())
    {
        if (m_pending.contains(key))
        {
            throw std::out_of_range(std::format("ToggleRegistry: key \"{}\" has a pending value but is not declared", key));
        }
        throw std::out_of_range(std::format("ToggleRegistry: key \"{}\" is not declared", key));
    }
    return it->second;
}

ToggleValue ToggleRegistry::get_locked(std::string const & key) const
{
    Entry const & entry = entry_locked(key);
    entry.read = true;
    if (entry.spec.mode == ToggleMode::Latched)
    {
        entry.latched = true;
    }
    return entry.effective;
}

int64_t ToggleRegistry::choice_index_locked(std::string const & key) const
{
    Entry const & entry = entry_locked(key);
    if (entry.spec.type != ToggleType::Choice)
    {
        throw std::invalid_argument(std::format("ToggleRegistry: key \"{}\" is not a choice", key));
    }
    ToggleValue const value = get_locked(key);
    auto const it = std::ranges::find(entry.spec.choices, std::get<std::string>(value));
    return std::distance(entry.spec.choices.begin(), it);
}

ToggleValue ToggleRegistry::get(std::string const & key) const
{
    std::scoped_lock const guard(m_mutex);
    return get_locked(key);
}

int64_t ToggleRegistry::choice_index(std::string const & key) const
{
    std::scoped_lock const guard(m_mutex);
    return choice_index_locked(key);
}

void ToggleRegistry::recompute_locked(Entry & entry)
{
    for (size_t layer = TOGGLE_LAYER_COUNT; layer-- > 0;)
    {
        if (std::optional<ToggleValue> const & slot = entry.slots[layer]; slot)
        {
            entry.effective = *slot;
            entry.effective_layer = static_cast<ToggleLayer>(layer);
            entry.effective_source = entry.sources[layer];
            return;
        }
    }
}

void ToggleRegistry::store_register(Entry const & entry)
{
    if (entry.reg == nullptr)
    {
        return;
    }
    uint64_t bits = 0;
    switch (entry.spec.type)
    {
    case ToggleType::Bool:
        bits = std::get<bool>(entry.effective) ? 1 : 0;
        break;
    case ToggleType::Int:
        bits = std::bit_cast<uint64_t>(std::get<int64_t>(entry.effective));
        break;
    case ToggleType::Real:
        bits = std::bit_cast<uint64_t>(std::get<double>(entry.effective));
        break;
    case ToggleType::Choice:
    {
        auto const it = std::ranges::find(entry.spec.choices, std::get<std::string>(entry.effective));
        bits = static_cast<uint64_t>(std::distance(entry.spec.choices.begin(), it));
        break;
    }
    case ToggleType::String:
        return;
    }
    entry.reg->store(bits, std::memory_order_relaxed);
}

void ToggleRegistry::warn_locked(std::string const & key, std::string const & source, std::string const & message)
{
    m_warnings.push_back(ToggleWarning{.key = key, .source = source, .message = message});
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity) The write path is one sequence of checks.
std::optional<ToggleChange> ToggleRegistry::apply_locked(Write const & write, bool lenient)
{
    auto fail = [&](std::string const & message) -> std::optional<ToggleChange>
    {
        if (!lenient)
        {
            throw std::invalid_argument(std::format("ToggleRegistry: key \"{}\": {}", write.key, message));
        }
        warn_locked(write.key, write.source, message);
        return std::nullopt;
    };

    if (write.layer == ToggleLayer::Default)
    {
        return fail("the default layer is set only by the declaration");
    }
    std::string const key = resolve_retired_locked(write.key, !lenient);
    if (key.empty())
    {
        return std::nullopt;
    }
    auto const layer = static_cast<size_t>(write.layer);

    auto it = m_entries.find(key);
    if (it == m_entries.end() && declare_from_family_locked(key))
    {
        it = m_entries.find(key);
    }
    if (it == m_entries.end())
    {
        if (!valid_key(key))
        {
            return fail("does not match the key grammar");
        }
        if (m_settled && !write.from_file)
        {
            return fail("is not declared");
        }
        if (write.value)
        {
            m_pending[key][layer] = PendingValue{.value = *write.value, .from_text = write.from_text, .source = write.source};
        }
        else if (m_pending.contains(key))
        {
            m_pending[key][layer].reset();
        }
        if (write.layer == ToggleLayer::User && !write.from_file)
        {
            m_dirty_user.insert(key);
        }
        return std::nullopt;
    }

    Entry & entry = it->second;
    if ((entry.spec.layers & toggle_layer_bit(write.layer)) == 0)
    {
        return fail(std::format("the {} layer may not set this key", toggle_layer_name(write.layer)));
    }
    std::optional<ToggleValue> value = write.value;
    if (value)
    {
        if (std::optional<std::string> const err = coerce(entry.spec, *value, write.from_text))
        {
            return fail(*err);
        }
    }

    // A test owns the process while it runs, so its layer reopens the latch and
    // the next read latches the value the test put in force.
    if (entry.latched && write.layer == ToggleLayer::Test)
    {
        entry.latched = false;
    }
    if (entry.latched)
    {
        if (write.layer != ToggleLayer::User)
        {
            return fail("the key is latched; the change could never take effect");
        }
        entry.slots[layer] = value;
        entry.sources[layer] = value ? write.source : std::string();
        if (!write.from_file)
        {
            m_dirty_user.insert(key);
        }
        // The next start reads the saved value, or the default once it is reset.
        ToggleValue const & next = value ? *value : entry.spec.default_value;
        entry.restart_pending = next != entry.effective;
        return std::nullopt;
    }

    entry.slots[layer] = std::move(value);
    entry.sources[layer] = entry.slots[layer] ? write.source : std::string();
    if (write.layer == ToggleLayer::User && !write.from_file)
    {
        m_dirty_user.insert(key);
    }
    ToggleValue const old_value = entry.effective;
    recompute_locked(entry);
    if (old_value == entry.effective)
    {
        return std::nullopt;
    }
    store_register(entry);
    return ToggleChange{
        .key = key,
        .old_value = old_value,
        .new_value = entry.effective,
        .layer = entry.effective_layer,
        .source = entry.effective_source,
    };
}

std::optional<std::string> ToggleRegistry::check_write_locked(Write const & write)
{
    if (write.layer == ToggleLayer::Default)
    {
        return "the default layer is set only by the declaration";
    }
    std::string const key = resolve_retired_locked(write.key, true);
    ToggleSpec const * spec = nullptr;
    Entry const * entry = nullptr;
    if (auto const it = m_entries.find(key); it != m_entries.end())
    {
        entry = &it->second;
        spec = &entry->spec;
    }
    else
    {
        spec = family_locked(key);
    }
    if (spec == nullptr)
    {
        if (!valid_key(key))
        {
            return "does not match the key grammar";
        }
        if (m_settled && !write.from_file)
        {
            return "is not declared";
        }
        return std::nullopt;
    }
    if ((spec->layers & toggle_layer_bit(write.layer)) == 0)
    {
        return std::format("the {} layer may not set this key", toggle_layer_name(write.layer));
    }
    if (write.value)
    {
        ToggleValue value = *write.value;
        if (std::optional<std::string> err = coerce(*spec, value, write.from_text))
        {
            return err;
        }
    }
    if (entry != nullptr && entry->latched && write.layer != ToggleLayer::User && write.layer != ToggleLayer::Test)
    {
        return "the key is latched; the change could never take effect";
    }
    return std::nullopt;
}

void ToggleRegistry::submit(Write write, bool lenient)
{
    std::vector<ToggleChange> changes;
    {
        std::scoped_lock const guard(m_mutex);
        if (m_batch_depth > 0 && m_batch_thread == std::this_thread::get_id())
        {
            // Check now so the error surfaces at the write, not at the end of the batch.
            if (std::optional<std::string> const err = check_write_locked(write))
            {
                throw std::invalid_argument(std::format("ToggleRegistry: key \"{}\": {}", write.key, *err));
            }
            m_batch.push_back(std::move(write));
            return;
        }
        if (std::optional<ToggleChange> change = apply_locked(write, lenient))
        {
            changes.push_back(std::move(*change));
        }
    }
    notify(changes);
}

void ToggleRegistry::set(std::string const & key, ToggleValue const & value, ToggleLayer layer, std::string const & source)
{
    submit(Write{.key = key, .value = value, .layer = layer, .source = source}, false);
}

void ToggleRegistry::set_text(std::string const & key, std::string const & text, ToggleLayer layer, std::string const & source)
{
    submit(Write{.key = key, .value = ToggleValue(text), .from_text = true, .layer = layer, .source = source}, false);
}

void ToggleRegistry::unset(std::string const & key, ToggleLayer layer)
{
    submit(Write{.key = key, .value = std::nullopt, .layer = layer, .source = ""}, false);
}

void ToggleRegistry::apply_set_arguments(std::vector<std::string> const & arguments)
{
    for (std::string const & argument : arguments)
    {
        size_t const eq = argument.find('=');
        if (eq == std::string::npos)
        {
            throw std::invalid_argument(std::format("--set expects key=value, got \"{}\"", argument));
        }
        submit(Write{.key = argument.substr(0, eq), .value = ToggleValue(argument.substr(eq + 1)), .from_text = true, .layer = ToggleLayer::Session, .source = "--set"}, true);
    }
}

void ToggleRegistry::apply_session_json(std::string const & text, std::string const & source)
{
    JsonValue doc;
    try
    {
        doc = JsonValue::parse(text);
    }
    catch (JsonError const & e)
    {
        std::scoped_lock const guard(m_mutex);
        warn_locked("", source, e.what());
        return;
    }
    if (!doc.is_object())
    {
        std::scoped_lock const guard(m_mutex);
        warn_locked("", source, "expected a JSON object");
        return;
    }
    for (auto const & [key, json] : doc.as_object())
    {
        std::optional<ToggleValue> const value = json_to_value(json);
        if (!value)
        {
            std::scoped_lock const guard(m_mutex);
            warn_locked(key, source, "expected a scalar value");
            continue;
        }
        submit(Write{.key = key, .value = value, .layer = ToggleLayer::Session, .source = source}, true);
    }
}

ToggleExplanation ToggleRegistry::explain(std::string const & key) const
{
    std::scoped_lock const guard(m_mutex);
    Entry const & entry = entry_locked(key);
    ToggleExplanation out;
    out.key = key;
    out.value = entry.effective;
    out.layer = entry.effective_layer;
    out.source = entry.effective_source;
    out.default_value = entry.spec.default_value;
    out.layer_values = entry.slots;
    out.layer_sources = entry.sources;
    out.restart_pending = entry.restart_pending;
    out.spec = entry.spec;
    return out;
}

std::string ToggleRegistry::report() const
{
    std::scoped_lock const guard(m_mutex);
    std::string out;
    for (auto const & [key, entry] : m_entries)
    {
        if (entry.effective_layer == ToggleLayer::Default)
        {
            continue;
        }
        std::string const & source = entry.effective_source;
        out += std::format("{} = {}  [{}{}{}]\n", key, toggle_value_text(entry.effective), toggle_layer_name(entry.effective_layer), source.empty() ? "" : ": ", source);
    }
    for (auto const & [key, values] : m_pending)
    {
        for (size_t layer = 1; layer < TOGGLE_LAYER_COUNT; ++layer)
        {
            if (std::optional<PendingValue> const & pv = values[layer]; pv)
            {
                out += std::format("{} = {}  [{}: {}; not declared]\n", key, toggle_value_text(pv->value), toggle_layer_name(static_cast<ToggleLayer>(layer)), pv->source);
            }
        }
    }
    return out;
}

ToggleWatch ToggleRegistry::on_change(std::string const & pattern, std::function<void(ToggleChange const &)> callback)
{
    std::scoped_lock const guard(m_observers->mutex);
    uint64_t const id = ++m_observers->next_id;
    m_observers->map[pattern].emplace_back(id, std::make_shared<std::function<void(ToggleChange const &)>>(std::move(callback)));
    return ToggleWatch(m_observers, pattern, id);
}

void ToggleRegistry::clear_observers()
{
    std::scoped_lock const guard(m_observers->mutex);
    m_observers->map.clear();
}

void ToggleRegistry::notify(std::vector<ToggleChange> const & changes) const
{
    for (ToggleChange const & change : changes)
    {
        std::vector<detail::ToggleRegistryObservers::callback_type> callbacks;
        {
            std::scoped_lock const guard(m_observers->mutex);
            auto collect = [&](std::string const & pattern)
            {
                auto const it = m_observers->map.find(pattern);
                if (it != m_observers->map.end())
                {
                    for (auto const & pr : it->second)
                    {
                        callbacks.push_back(pr.second);
                    }
                }
            };
            // Walk the dotted segments, so the cost grows with the key depth.
            collect("");
            for (size_t pos = change.key.find('.'); pos != std::string::npos; pos = change.key.find('.', pos + 1))
            {
                collect(change.key.substr(0, pos + 1));
            }
            collect(change.key);
        }
        for (auto const & callback : callbacks)
        {
            try
            {
                (*callback)(change);
            }
            catch (...) // NOLINT(bugprone-empty-catch) A throwing observer must not stop the others.
            {
            }
        }
    }
}

void ToggleRegistry::begin_batch()
{
    std::scoped_lock const guard(m_mutex);
    if (m_batch_depth > 0 && m_batch_thread != std::this_thread::get_id())
    {
        throw std::runtime_error("ToggleRegistry: another thread holds an open batch");
    }
    m_batch_thread = std::this_thread::get_id();
    m_batch_marks.push_back(m_batch.size());
    ++m_batch_depth;
}

void ToggleRegistry::end_batch()
{
    std::vector<ToggleChange> changes;
    {
        std::scoped_lock const guard(m_mutex);
        if (m_batch_depth == 0)
        {
            return;
        }
        --m_batch_depth;
        m_batch_marks.pop_back();
        if (m_batch_depth > 0)
        {
            return;
        }
        std::vector<Write> writes;
        writes.swap(m_batch);
        // A read inside the batch may have latched a key since its write was
        // checked, so check them all again before any applies.
        for (Write const & write : writes)
        {
            if (std::optional<std::string> const err = check_write_locked(write))
            {
                throw std::invalid_argument(std::format("ToggleRegistry: key \"{}\": {}; the batch was not applied", write.key, *err));
            }
        }
        std::map<std::string, ToggleChange> merged;
        for (Write const & write : writes)
        {
            if (std::optional<ToggleChange> change = apply_locked(write, false))
            {
                auto const [it, inserted] = merged.try_emplace(change->key, *change);
                if (!inserted)
                {
                    it->second.new_value = change->new_value;
                    it->second.layer = change->layer;
                    it->second.source = change->source;
                }
            }
        }
        for (auto & [key, change] : merged)
        {
            if (change.old_value != change.new_value)
            {
                changes.push_back(std::move(change));
            }
        }
    }
    notify(changes);
}

void ToggleRegistry::abort_batch()
{
    std::scoped_lock const guard(m_mutex);
    if (m_batch_depth == 0)
    {
        return;
    }
    m_batch.resize(m_batch_marks.back());
    m_batch_marks.pop_back();
    --m_batch_depth;
}

std::vector<std::string> ToggleRegistry::pending_keys() const
{
    std::scoped_lock const guard(m_mutex);
    std::vector<std::string> out;
    for (auto const & [key, values] : m_pending)
    {
        if (std::ranges::any_of(values, [](auto const & v)
                                { return v.has_value(); }))
        {
            out.push_back(key);
        }
    }
    return out;
}

std::vector<std::string> ToggleRegistry::settle(bool strict)
{
    std::vector<std::string> const pending = pending_keys();
    {
        std::scoped_lock const guard(m_mutex);
        m_settled = true;
    }
    if (strict && !pending.empty())
    {
        std::string names;
        for (std::string const & key : pending)
        {
            names += (names.empty() ? "" : ", ") + key;
        }
        throw std::runtime_error("ToggleRegistry::settle: values for undeclared keys: " + names);
    }
    return pending;
}

bool ToggleRegistry::settled() const
{
    std::scoped_lock const guard(m_mutex);
    return m_settled;
}

std::vector<ToggleWarning> ToggleRegistry::warnings() const
{
    std::scoped_lock const guard(m_mutex);
    return m_warnings;
}

void ToggleRegistry::clear_warnings()
{
    std::scoped_lock const guard(m_mutex);
    m_warnings.clear();
}

std::vector<std::string> ToggleRegistry::unread_keys() const
{
    std::scoped_lock const guard(m_mutex);
    std::vector<std::string> out;
    for (auto const & [key, entry] : m_entries)
    {
        if (!entry.read && !entry.spec.gui_only)
        {
            out.push_back(key);
        }
    }
    return out;
}

void ToggleRegistry::reset_read_marks()
{
    std::scoped_lock const guard(m_mutex);
    for (auto & [key, entry] : m_entries)
    {
        entry.read = false;
    }
}

std::vector<std::string> ToggleRegistry::check_lifecycle(std::string const & today) const
{
    std::scoped_lock const guard(m_mutex);
    std::vector<std::string> out;
    for (auto const & [key, entry] : m_entries)
    {
        ToggleCategory const category = entry.spec.category;
        bool const needs_expiry = category == ToggleCategory::Release || category == ToggleCategory::Experiment;
        if (needs_expiry && entry.spec.expires.empty())
        {
            out.push_back(std::format("{}: a {} key needs an expiry date", key, toggle_category_name(category)));
        }
        else if (!entry.spec.expires.empty() && entry.spec.expires < today)
        {
            out.push_back(std::format("{}: expired on {}", key, entry.spec.expires));
        }
    }
    for (auto const & [key, retired] : m_retired)
    {
        if (retired.until < today)
        {
            out.push_back(std::format("{}: retired key past its removal date {}", key, retired.until));
        }
    }
    return out;
}

std::string ToggleRegistry::today()
{
    auto const now = std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now());
    return std::format("{:%Y-%m-%d}", std::chrono::year_month_day{now});
}

std::string ToggleRegistry::config_home()
{
    std::string home = getenv_string("SOLVCON_CONFIG_HOME");
    if (!home.empty())
    {
        return home;
    }
    std::string base = getenv_string("XDG_CONFIG_HOME");
    if (base.empty())
    {
        std::string user = getenv_string("HOME"); // NOLINT(misc-const-correctness) Windows falls back.
#ifdef _WIN32
        if (user.empty())
        {
            user = getenv_string("USERPROFILE");
        }
#endif // _WIN32
        base = (std::filesystem::path(user) / ".config").string();
    }
    return (std::filesystem::path(base) / "solvcon").string();
}

std::string ToggleRegistry::default_user_file()
{
    return (std::filesystem::path(config_home()) / "settings.json").string();
}

void ToggleRegistry::load_user_file(std::string const & path)
{
    {
        std::scoped_lock const guard(m_mutex);
        m_user_file = path;
        m_user_file_loaded = true;
        m_user_file_readonly = false;
    }
    bool exists = false;
    std::string const text = read_file(path, exists);
    if (!exists)
    {
        return;
    }
    auto warn = [this, &path](std::string const & key, std::string const & message)
    {
        std::scoped_lock const guard(m_mutex);
        warn_locked(key, path, message);
    };
    JsonValue doc;
    try
    {
        doc = JsonValue::parse(text);
    }
    catch (JsonError const & e)
    {
        warn("", e.what());
        return;
    }
    if (!doc.is_object())
    {
        warn("", "expected a JSON object");
        return;
    }
    JsonValue::object_type const & top = doc.as_object();
    auto const format = top.find("format");
    if (format == top.end() || !format->second.is_int())
    {
        warn("", "missing the integer \"format\"");
    }
    else if (format->second.as_int() > FILE_FORMAT)
    {
        // A newer version wrote the file; read what this version knows, but never write it back.
        warn("", std::format("format {} is newer than {}; the file is read only", format->second.as_int(), FILE_FORMAT));
        std::scoped_lock const guard(m_mutex);
        m_user_file_readonly = true;
    }
    auto const settings = top.find("settings");
    if (settings == top.end())
    {
        return;
    }
    if (!settings->second.is_object())
    {
        warn("", "\"settings\" is not an object");
        return;
    }
    for (auto const & [key, json] : settings->second.as_object())
    {
        std::optional<ToggleValue> const value = json_to_value(json);
        if (!value)
        {
            if (!json.is_null())
            {
                warn(key, "expected a scalar value");
            }
            continue;
        }
        submit(Write{.key = key, .value = value, .from_file = true, .layer = ToggleLayer::User, .source = path}, true);
    }
}

void ToggleRegistry::ensure_user_file_loaded()
{
    {
        std::scoped_lock const guard(m_mutex);
        if (m_user_file_loaded)
        {
            return;
        }
    }
    load_user_file(default_user_file());
}

std::optional<ToggleValue> ToggleRegistry::user_value_locked(std::string const & key) const
{
    auto const user = static_cast<size_t>(ToggleLayer::User);
    auto const it = m_entries.find(key);
    if (it != m_entries.end())
    {
        return it->second.slots[user];
    }
    auto const pending = m_pending.find(key);
    if (pending != m_pending.end())
    {
        if (std::optional<PendingValue> const & pv = pending->second[user]; pv)
        {
            return pv->value;
        }
    }
    return std::nullopt;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity) Collect, lock, merge and replace in one place.
void ToggleRegistry::save_user_file(std::string const & path)
{
    std::map<std::string, std::optional<ToggleValue>> changes;
    {
        std::scoped_lock const guard(m_mutex);
        if (m_user_file_readonly && path == m_user_file)
        {
            throw std::runtime_error(std::format("ToggleRegistry: \"{}\" has a newer format and is not written", path));
        }
        for (std::string const & key : m_dirty_user)
        {
            changes[key] = user_value_locked(key);
        }
    }

    std::filesystem::path const target(path);
    if (target.has_parent_path())
    {
        std::filesystem::create_directories(target.parent_path());
    }
    FileLock const lock(path + ".lock");

    // Re-read under the lock and merge only this process's changes, so a
    // concurrent pilot or job keeps the keys it saved.
    JsonValue::object_type top;
    JsonValue::object_type settings;
    bool exists = false;
    std::string const text = read_file(path, exists);
    if (exists)
    {
        try
        {
            JsonValue const doc = JsonValue::parse(text);
            if (doc.is_object())
            {
                top = doc.as_object();
                auto const it = top.find("settings");
                if (it != top.end() && it->second.is_object())
                {
                    settings = it->second.as_object();
                }
            }
        }
        catch (JsonError const &)
        {
            // Keep the unreadable file for the user instead of losing it.
            std::filesystem::copy_file(target, path + ".bad", std::filesystem::copy_options::overwrite_existing);
        }
    }
    for (auto const & [key, value] : changes)
    {
        if (value)
        {
            settings[key] = value_to_json(*value);
        }
        else
        {
            settings.erase(key);
        }
    }
    top["format"] = JsonValue(FILE_FORMAT);
    top["settings"] = JsonValue(std::move(settings));

    std::string const tmp = std::format("{}.tmp", path);
    {
        std::ofstream stream(tmp, std::ios::binary | std::ios::trunc);
        stream << JsonValue(std::move(top)).dump();
        if (!stream)
        {
            throw std::runtime_error(std::format("ToggleRegistry: cannot write \"{}\"", tmp));
        }
    }
    std::filesystem::rename(tmp, target);

    // A write that landed while the file was written stays dirty, so the next
    // save carries it.
    std::scoped_lock const guard(m_mutex);
    for (auto const & [key, value] : changes)
    {
        if (user_value_locked(key) == value)
        {
            m_dirty_user.erase(key);
        }
    }
}

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
