#pragma once

/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

/**
 * @file
 * The declared settings registry.
 *
 * Every setting is declared once with its type, default, documentation, owner
 * and lifecycle. Values arrive in ordered layers, the registry keeps the value
 * of each layer, and explain() tells where the effective value came from.
 *
 * The registry depends only on the standard library, so a pure C++ program can
 * read its settings without Qt or Python.
 *
 * @ingroup group_core
 */

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace solvcon
{

/**
 * Lifecycle category of a toggle (Fowler's feature-flag categories).
 *
 * The category enforces nothing by itself; it records the expected lifetime
 * so a lint or test can flag, for example, a release toggle that outlived its
 * feature. Ops and UI settings are long-lived; a release toggle is removed
 * once its feature lands.
 *
 * @ingroup group_core
 */
enum class ToggleCategory : uint8_t
{
    Release,
    Ops,
    Experiment,
    Preference,
    Debug,
}; /* end enum class ToggleCategory */

/**
 * Value type of a setting.
 *
 * Integer width and numeric ranges are validators, not storage types. A choice
 * is a closed list of names stored as its index.
 *
 * @ingroup group_core
 */
enum class ToggleType : uint8_t
{
    Bool,
    Int,
    Real,
    String,
    Choice,
}; /* end enum class ToggleType */

/**
 * How code consumes a setting.
 *
 * @ingroup group_core
 */
enum class ToggleMode : uint8_t
{
    /// An atomic register; a change after the first read takes effect at once.
    Live,
    /// The first consumer read fixes the value for the life of the process.
    Latched,
    /// Read by key under the lock, returning a copy.
    Lookup,
}; /* end enum class ToggleMode */

/**
 * Source layer of a value. A higher layer wins.
 *
 * @ingroup group_core
 */
enum class ToggleLayer : uint8_t
{
    Default,
    User,
    Session,
    Runtime,
    Test,
}; /* end enum class ToggleLayer */

inline constexpr size_t TOGGLE_LAYER_COUNT = 5;

/// Bit mask naming every layer.
inline constexpr uint8_t TOGGLE_ALL_LAYERS = (1U << TOGGLE_LAYER_COUNT) - 1U;

constexpr uint8_t toggle_layer_bit(ToggleLayer layer) { return static_cast<uint8_t>(1U << static_cast<uint8_t>(layer)); }

char const * toggle_type_name(ToggleType type);
char const * toggle_mode_name(ToggleMode mode);
char const * toggle_layer_name(ToggleLayer layer);
char const * toggle_category_name(ToggleCategory category);

/**
 * A setting value at the API surface. A choice travels as its name.
 *
 * @ingroup group_core
 */
using ToggleValue = std::variant<bool, int64_t, double, std::string>;

std::string toggle_value_text(ToggleValue const & value);

/**
 * The declaration of one setting.
 *
 * @ingroup group_core
 */
struct ToggleSpec
{
    // The {} initializers let a designated initializer skip a member without
    // clang's -Wmissing-designated-field-initializers.
    // NOLINTBEGIN(readability-redundant-member-init)
    std::string key{};
    ToggleType type = ToggleType::Bool;
    ToggleValue default_value = false;
    std::string doc{};
    std::string owner{};
    ToggleCategory category = ToggleCategory::Ops;
    ToggleMode mode = ToggleMode::Live;
    /// Inclusive bounds for an integer or a real.
    std::optional<double> min_value{};
    std::optional<double> max_value{};
    /// The names of a choice, in index order.
    std::vector<std::string> choices{};
    /// Removal date as YYYY-MM-DD; required for release and experiment keys.
    std::string expires{};
    /// Bit mask of the layers allowed to set the key.
    uint8_t layers = TOGGLE_ALL_LAYERS;
    /// Read only on a GUI path, so a headless coverage run does not flag it.
    bool gui_only = false;
    // NOLINTEND(readability-redundant-member-init)
}; /* end struct ToggleSpec */

/**
 * A change delivered to an on_change callback.
 *
 * @ingroup group_core
 */
struct ToggleChange
{
    std::string key;
    ToggleValue old_value;
    ToggleValue new_value;
    ToggleLayer layer = ToggleLayer::Default;
    std::string source;
}; /* end struct ToggleChange */

/**
 * Why a setting has the value it has.
 *
 * @ingroup group_core
 */
struct ToggleExplanation
{
    std::string key;
    ToggleValue value;
    ToggleLayer layer = ToggleLayer::Default;
    std::string source;
    ToggleValue default_value;
    std::array<std::optional<ToggleValue>, TOGGLE_LAYER_COUNT> layer_values;
    std::array<std::string, TOGGLE_LAYER_COUNT> layer_sources;
    /// A user-layer write to a latched key that waits for a restart.
    bool restart_pending = false;
    ToggleSpec spec;
}; /* end struct ToggleExplanation */

/**
 * A problem found while loading values, reported without raising.
 *
 * @ingroup group_core
 */
struct ToggleWarning
{
    std::string key;
    std::string source;
    std::string message;
}; /* end struct ToggleWarning */

namespace detail
{

struct ToggleRegistryObservers
{
    using callback_type = std::shared_ptr<std::function<void(ToggleChange const &)>>;
    std::mutex mutex;
    uint64_t next_id = 0;
    std::map<std::string, std::vector<std::pair<uint64_t, callback_type>>> map;
}; /* end struct ToggleRegistryObservers */

} /* end namespace detail */

/**
 * RAII handle for one registry subscription; dropping it unsubscribes.
 *
 * @ingroup group_core
 */
class ToggleWatch
{

public:

    ToggleWatch() = default;
    ToggleWatch(std::shared_ptr<detail::ToggleRegistryObservers> const & observers, std::string pattern, uint64_t id)
        : m_observers(observers)
        , m_pattern(std::move(pattern))
        , m_id(id)
    {
    }
    ToggleWatch(ToggleWatch const &) = delete;
    ToggleWatch & operator=(ToggleWatch const &) = delete;
    ToggleWatch(ToggleWatch && other) noexcept { swap(other); }
    ToggleWatch & operator=(ToggleWatch && other) noexcept
    {
        if (this != &other)
        {
            reset();
            swap(other);
        }
        return *this;
    }
    ~ToggleWatch() { reset(); }

    bool active() const { return !m_observers.expired() && m_id != 0; }
    void reset();

private:

    void swap(ToggleWatch & other) noexcept
    {
        m_observers.swap(other.m_observers);
        m_pattern.swap(other.m_pattern);
        std::swap(m_id, other.m_id);
    }

    std::weak_ptr<detail::ToggleRegistryObservers> m_observers;
    std::string m_pattern;
    uint64_t m_id = 0;

}; /* end class ToggleWatch */

class ToggleRegistry;

/**
 * Read-only handle to the register of a live setting.
 *
 * A read is one relaxed atomic load. The handle cannot write, so no write can
 * skip validation or notification.
 *
 * @ingroup group_core
 */
template <typename T>
class ToggleHandle
{

public:

    ToggleHandle() = default;

    bool valid() const { return nullptr != m_register; }
    explicit operator bool() const { return valid(); }

    T load() const
    {
        if (!valid())
        {
            throw std::out_of_range("ToggleHandle: invalid handle");
        }
        uint64_t const bits = m_register->load(std::memory_order_relaxed);
        if constexpr (std::is_same_v<T, bool>)
        {
            return bits != 0;
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            return std::bit_cast<double>(bits);
        }
        else
        {
            return static_cast<T>(std::bit_cast<int64_t>(bits));
        }
    }

private:

    friend class ToggleRegistry;

    explicit ToggleHandle(std::atomic<uint64_t> const * reg)
        : m_register(reg)
    {
    }

    std::atomic<uint64_t> const * m_register = nullptr;

}; /* end class ToggleHandle */

/**
 * The declared settings registry.
 *
 * @ingroup group_core
 */
class ToggleRegistry
{

public:

    /// The process-wide registry.
    static ToggleRegistry & instance();

    ToggleRegistry() = default;
    ToggleRegistry(ToggleRegistry const &) = delete;
    ToggleRegistry(ToggleRegistry &&) = delete;
    ToggleRegistry & operator=(ToggleRegistry const &) = delete;
    ToggleRegistry & operator=(ToggleRegistry &&) = delete;
    ~ToggleRegistry() = default;

    /// True when the key matches the dotted lowercase key grammar.
    static bool valid_key(std::string const & key);

    /**
     * Declare a setting. A second declaration with the same type and default
     * is idempotent; any other difference is an error. Pending values for the
     * key are validated and applied.
     */
    void declare(ToggleSpec spec);

    /**
     * Declare a family of keys made at runtime. The pattern ends in ".*";
     * every key under the prefix is declared from the template on first use.
     */
    void declare_family(std::string const & pattern, ToggleSpec spec);

    /// Map a removed key to its replacement until the given date.
    void retire(std::string const & old_key, std::string const & new_key, std::string const & until);

    bool declared(std::string const & key) const;
    std::vector<std::string> keys() const;
    ToggleSpec spec(std::string const & key) const;

    /// Read the effective value; marks the key read and latches a latched key.
    ToggleValue get(std::string const & key) const;
    template <typename T>
    T get_as(std::string const & key) const;
    /// The index of a choice key's effective value.
    int64_t choice_index(std::string const & key) const;

    /// Bind a read-only handle to a live key of a scalar type.
    template <typename T>
    ToggleHandle<T> handle(std::string const & key) const;

    /**
     * Set a value in a layer.
     *
     * The value is validated against the declaration and an invalid value
     * raises. A write to an undeclared key is held as pending until the key
     * is declared, or raises once the registry has settled.
     */
    void set(std::string const & key, ToggleValue const & value, ToggleLayer layer = ToggleLayer::Runtime, std::string const & source = "");
    /// A string literal is a string, not the bool it would otherwise convert to.
    void set(std::string const & key, char const * value, ToggleLayer layer = ToggleLayer::Runtime, std::string const & source = "")
    {
        set(key, ToggleValue(std::string(value)), layer, source);
    }
    /// Set from text, as a --set argument would, converted by the declared type.
    void set_text(std::string const & key, std::string const & text, ToggleLayer layer, std::string const & source = "");
    /// Clear a layer's value; the next lower layer takes over.
    void unset(std::string const & key, ToggleLayer layer = ToggleLayer::Runtime);

    /// Apply "key=value" arguments to the session layer, split at the first "=".
    void apply_set_arguments(std::vector<std::string> const & arguments);
    /// Apply a JSON object of values to the session layer.
    void apply_session_json(std::string const & text, std::string const & source = "SOLVCON_SETTINGS");

    ToggleExplanation explain(std::string const & key) const;
    /// Every value that differs from its default, with the layer that set it.
    std::string report() const;

    /**
     * Subscribe to a key or to a namespace prefix ending in ".". An empty
     * pattern watches every key. Callbacks run on the writer's thread after
     * the lock is released.
     */
    [[nodiscard]] ToggleWatch on_change(std::string const & pattern, std::function<void(ToggleChange const &)> callback);
    void clear_observers();

    /// Buffer the writes of this thread until the matching end_batch.
    void begin_batch();
    /**
     * Apply the buffered writes in one step and fire each changed key once.
     * Every write is checked first, so a batch applies all or nothing.
     */
    void end_batch();
    /// Drop the writes buffered since the matching begin_batch.
    void abort_batch();

    /**
     * Report the keys still pending. In strict mode a pending key is an error.
     * After settling, a write to an undeclared key raises.
     */
    std::vector<std::string> settle(bool strict = false);
    bool settled() const;
    std::vector<std::string> pending_keys() const;

    std::vector<ToggleWarning> warnings() const;
    void clear_warnings();

    /// Declared keys that no consumer read; gui_only keys are left out.
    std::vector<std::string> unread_keys() const;
    void reset_read_marks();

    /// Lifecycle problems as of the given YYYY-MM-DD date.
    std::vector<std::string> check_lifecycle(std::string const & today) const;
    static std::string today();

    /// The configuration directory: SOLVCON_CONFIG_HOME, else XDG_CONFIG_HOME/solvcon, else ~/.config/solvcon.
    static std::string config_home();
    static std::string default_user_file();

    /**
     * Read the user layer from a settings file. A missing file is empty; a
     * malformed file or value is reported as a warning and never raises.
     */
    void load_user_file(std::string const & path);
    /// Load the default user file once per process.
    void ensure_user_file_loaded();
    /**
     * Merge the user-layer keys this process changed into the file, under an
     * advisory lock, keeping every other key in the file.
     */
    void save_user_file(std::string const & path);
    void save_user_file() { save_user_file(m_user_file.empty() ? default_user_file() : m_user_file); }
    std::string const & user_file() const { return m_user_file; }

    /// Hold the lock while reading several keys, for a consistent snapshot.
    class SnapshotReader
    {

    public:

        explicit SnapshotReader(ToggleRegistry const & registry)
            : m_registry(&registry)
            , m_guard(registry.m_mutex)
        {
        }

        template <typename T>
        T get(std::string const & key) const
        {
            return std::get<T>(m_registry->get_locked(key));
        }
        int64_t choice_index(std::string const & key) const { return m_registry->choice_index_locked(key); }

    private:

        ToggleRegistry const * m_registry;
        std::unique_lock<std::mutex> m_guard;

    }; /* end class SnapshotReader */

    SnapshotReader snapshot() const { return SnapshotReader(*this); }

    /// The current format number of the settings file.
    static constexpr int64_t FILE_FORMAT = 1;

private:

    struct Entry
    {
        ToggleSpec spec;
        std::array<std::optional<ToggleValue>, TOGGLE_LAYER_COUNT> slots;
        std::array<std::string, TOGGLE_LAYER_COUNT> sources;
        ToggleValue effective;
        ToggleLayer effective_layer = ToggleLayer::Default;
        // A user write to a latched key changes its slot source but not the value in force.
        std::string effective_source;
        std::atomic<uint64_t> * reg = nullptr;
        mutable bool read = false;
        mutable bool latched = false;
        bool restart_pending = false;
    }; /* end struct Entry */

    struct PendingValue
    {
        ToggleValue value;
        bool from_text = false;
        std::string source;
    }; /* end struct PendingValue */

    struct Write
    {
        std::string key;
        std::optional<ToggleValue> value;
        bool from_text = false;
        // A value read from the user file is not a change this process made.
        bool from_file = false;
        ToggleLayer layer = ToggleLayer::Runtime;
        std::string source;
    }; /* end struct Write */

    struct Retired
    {
        std::string new_key;
        std::string until;
    }; /* end struct Retired */

    ToggleValue get_locked(std::string const & key) const;
    int64_t choice_index_locked(std::string const & key) const;
    Entry const & entry_locked(std::string const & key) const;

    static void check_spec(ToggleSpec const & spec);
    void check_namespace_locked(std::string const & key) const;
    std::string resolve_retired_locked(std::string const & key, bool strict);
    ToggleSpec const * family_locked(std::string const & key) const;
    bool declare_from_family_locked(std::string const & key);
    void declare_locked(ToggleSpec spec);

    // Convert and validate a value against a declaration, or return an error message.
    static std::optional<std::string> coerce(ToggleSpec const & spec, ToggleValue & value, bool from_text);

    // Apply one write under the lock. Returns the change to fire, if any. A
    // lenient write records a warning instead of raising.
    std::optional<ToggleChange> apply_locked(Write const & write, bool lenient);
    // Run every check apply_locked runs, without changing anything.
    std::optional<std::string> check_write_locked(Write const & write);
    std::optional<ToggleValue> user_value_locked(std::string const & key) const;
    static void recompute_locked(Entry & entry);
    static void store_register(Entry const & entry);
    void warn_locked(std::string const & key, std::string const & source, std::string const & message);

    void submit(Write write, bool lenient);
    void notify(std::vector<ToggleChange> const & changes) const;

    mutable std::mutex m_mutex;
    std::map<std::string, Entry> m_entries;
    std::deque<std::atomic<uint64_t>> m_registers;
    std::map<std::string, std::array<std::optional<PendingValue>, TOGGLE_LAYER_COUNT>> m_pending;
    std::map<std::string, ToggleSpec> m_families;
    std::map<std::string, Retired> m_retired;
    std::set<std::string> m_retired_warned;
    std::vector<ToggleWarning> m_warnings;
    // User-layer keys this process changed, for the merge on save.
    std::set<std::string> m_dirty_user;
    bool m_settled = false;
    bool m_user_file_loaded = false;
    bool m_user_file_readonly = false;
    std::string m_user_file;

    std::thread::id m_batch_thread;
    size_t m_batch_depth = 0;
    std::vector<Write> m_batch;
    // The size of m_batch at each open begin_batch, so an abort drops only its own level.
    std::vector<size_t> m_batch_marks;

    std::shared_ptr<detail::ToggleRegistryObservers> m_observers = std::make_shared<detail::ToggleRegistryObservers>();

}; /* end class ToggleRegistry */

template <typename T>
T ToggleRegistry::get_as(std::string const & key) const
{
    ToggleValue const value = get(key);
    if (!std::holds_alternative<T>(value))
    {
        throw std::invalid_argument("ToggleRegistry::get_as: key \"" + key + "\" has a different type");
    }
    return std::get<T>(value);
}

template <typename T>
ToggleHandle<T> ToggleRegistry::handle(std::string const & key) const
{
    std::scoped_lock const guard(m_mutex);
    Entry const & entry = entry_locked(key);
    bool type_ok = false;
    if constexpr (std::is_same_v<T, bool>)
    {
        type_ok = entry.spec.type == ToggleType::Bool;
    }
    else if constexpr (std::is_same_v<T, double>)
    {
        type_ok = entry.spec.type == ToggleType::Real;
    }
    else if constexpr (std::is_enum_v<T>)
    {
        type_ok = entry.spec.type == ToggleType::Choice;
    }
    else
    {
        type_ok = entry.spec.type == ToggleType::Int;
    }
    if (!type_ok || entry.spec.mode != ToggleMode::Live)
    {
        throw std::invalid_argument("ToggleRegistry::handle: key \"" + key + "\" is not a live key of this type");
    }
    entry.read = true;
    return ToggleHandle<T>(entry.reg);
}

/**
 * Scope guard for a batch of writes.
 *
 * @ingroup group_core
 */
class ToggleBatch
{

public:

    explicit ToggleBatch(ToggleRegistry & registry)
        : m_registry(&registry)
        , m_exceptions(std::uncaught_exceptions())
    {
        m_registry->begin_batch();
    }
    ToggleBatch(ToggleBatch const &) = delete;
    ToggleBatch(ToggleBatch &&) = delete;
    ToggleBatch & operator=(ToggleBatch const &) = delete;
    ToggleBatch & operator=(ToggleBatch &&) = delete;
    ~ToggleBatch() noexcept(false)
    {
        if (std::uncaught_exceptions() > m_exceptions)
        {
            m_registry->abort_batch();
        }
        else
        {
            m_registry->end_batch();
        }
    }

private:

    ToggleRegistry * m_registry;
    int m_exceptions;

}; /* end class ToggleBatch */

/**
 * Scoped test override: sets the test layer and clears it on exit.
 *
 * @ingroup group_core
 */
class ToggleOverride
{

public:

    ToggleOverride(ToggleRegistry & registry, std::string key, ToggleValue const & value)
        : m_registry(&registry)
        , m_key(std::move(key))
    {
        m_registry->set(m_key, value, ToggleLayer::Test, "override");
    }
    ToggleOverride(ToggleOverride const &) = delete;
    ToggleOverride(ToggleOverride &&) = delete;
    ToggleOverride & operator=(ToggleOverride const &) = delete;
    ToggleOverride & operator=(ToggleOverride &&) = delete;
    ~ToggleOverride()
    {
        try
        {
            m_registry->unset(m_key, ToggleLayer::Test);
        }
        catch (...) // NOLINT(bugprone-empty-catch) The key was declared when the override began.
        {
        }
    }

private:

    ToggleRegistry * m_registry;
    std::string m_key;

}; /* end class ToggleOverride */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
