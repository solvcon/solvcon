/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <gtest/gtest.h>

#ifdef Py_PYTHON_H
#error "Python.h should not be included."
#endif

#include <solvcon/toggle/registry.hpp>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace solvcon
{

namespace detail
{

enum class DrawTool : uint8_t
{
    Select,
    Line,
    Rectangle,
}; /* end enum class DrawTool */

ToggleSpec make_bool(std::string key)
{
    return ToggleSpec{.key = std::move(key), .type = ToggleType::Bool, .default_value = false, .doc = "A flag.", .owner = "test"};
}

ToggleSpec make_int(std::string key, int64_t value)
{
    return ToggleSpec{.key = std::move(key), .type = ToggleType::Int, .default_value = value, .doc = "A count.", .owner = "test"};
}

// The per-step snapshot a solver takes between steps.
struct StepSettings
{
    bool check_cfl = false;
    int64_t sub_iterations = 0;

    static StepSettings take(ToggleRegistry const & reg)
    {
        ToggleRegistry::SnapshotReader const reader = reg.snapshot();
        return StepSettings{
            .check_cfl = reader.get<bool>("solver.check_cfl"),
            .sub_iterations = reader.get<int64_t>("solver.sub_iterations"),
        };
    }
}; /* end struct StepSettings */

TEST(ToggleRegistryTest, higher_layer_wins)
{
    ToggleRegistry reg;
    reg.declare(make_int("solver.sub_iterations", 1));
    reg.set("solver.sub_iterations", int64_t{2}, ToggleLayer::User, "settings.json");
    reg.set("solver.sub_iterations", int64_t{3}, ToggleLayer::Session, "--set");
    EXPECT_EQ(reg.get_as<int64_t>("solver.sub_iterations"), 3);
    reg.unset("solver.sub_iterations", ToggleLayer::Session);
    EXPECT_EQ(reg.get_as<int64_t>("solver.sub_iterations"), 2);
    ToggleExplanation const ex = reg.explain("solver.sub_iterations");
    EXPECT_EQ(ex.layer, ToggleLayer::User);
    EXPECT_EQ(ex.source, "settings.json");
    EXPECT_EQ(std::get<int64_t>(ex.default_value), 1);
}

TEST(ToggleRegistryTest, write_is_validated)
{
    ToggleRegistry reg;
    ToggleSpec spec = make_int("a.n", 4);
    spec.min_value = 1;
    spec.max_value = 64;
    reg.declare(spec);
    reg.declare(make_bool("a.flag"));
    EXPECT_THROW(reg.set("a.n", int64_t{65}), std::invalid_argument);
    EXPECT_THROW(reg.set("a.flag", int64_t{1}), std::invalid_argument);
    EXPECT_EQ(reg.get_as<int64_t>("a.n"), 4);
    reg.set_text("a.n", "8", ToggleLayer::Session);
    EXPECT_EQ(reg.get_as<int64_t>("a.n"), 8);
}

TEST(ToggleRegistryTest, choice_reads_name_and_index)
{
    ToggleRegistry reg;
    reg.declare(ToggleSpec{
        .key = "pilot.draw.tool",
        .type = ToggleType::Choice,
        .default_value = std::string("select"),
        .doc = "The active draw tool.",
        .owner = "pilot.draw",
        .category = ToggleCategory::Preference,
        .choices = {"select", "line", "rectangle"},
    });
    reg.set("pilot.draw.tool", "rectangle", ToggleLayer::User);
    EXPECT_EQ(reg.get_as<std::string>("pilot.draw.tool"), "rectangle");
    EXPECT_EQ(reg.choice_index("pilot.draw.tool"), 2);
}

TEST(ToggleRegistryTest, unread_keys)
{
    ToggleRegistry reg;
    reg.declare(make_bool("a.read"));
    reg.declare(make_bool("a.unread"));
    reg.get("a.read");
    EXPECT_EQ(reg.unread_keys(), std::vector<std::string>{"a.unread"});
}

TEST(ToggleRegistryTest, handle_reads_live_value)
{
    ToggleRegistry reg;
    reg.declare(make_bool("solver.check_cfl"));
    ToggleHandle<bool> const h = reg.handle<bool>("solver.check_cfl");
    EXPECT_FALSE(h.load());
    reg.set("solver.check_cfl", true);
    EXPECT_TRUE(h.load());
    reg.set("solver.check_cfl", false, ToggleLayer::Test);
    EXPECT_FALSE(h.load());
    reg.unset("solver.check_cfl", ToggleLayer::Test);
    EXPECT_TRUE(h.load());
}

TEST(ToggleRegistryTest, handle_rejects_wrong_type_or_mode)
{
    ToggleRegistry reg;
    reg.declare(make_bool("a.flag"));
    ToggleSpec spec = make_int("a.lookup", 1);
    spec.mode = ToggleMode::Lookup;
    reg.declare(spec);
    EXPECT_THROW(reg.handle<int64_t>("a.flag"), std::invalid_argument);
    EXPECT_THROW(reg.handle<int64_t>("a.lookup"), std::invalid_argument);
    EXPECT_THROW(reg.handle<bool>("a.missing"), std::out_of_range);
}

TEST(ToggleRegistryTest, choice_handle_reads_enum)
{
    ToggleRegistry reg;
    reg.declare(ToggleSpec{
        .key = "pilot.draw.tool",
        .type = ToggleType::Choice,
        .default_value = std::string("select"),
        .doc = "The active draw tool.",
        .owner = "pilot.draw",
        .category = ToggleCategory::Preference,
        .choices = {"select", "line", "rectangle"},
    });
    ToggleHandle<DrawTool> const h = reg.handle<DrawTool>("pilot.draw.tool");
    EXPECT_EQ(h.load(), DrawTool::Select);
    reg.set("pilot.draw.tool", std::string("rectangle"), ToggleLayer::User);
    EXPECT_EQ(h.load(), DrawTool::Rectangle);
    EXPECT_EQ(reg.choice_index("pilot.draw.tool"), 2);
}

TEST(ToggleRegistryTest, registers_keep_their_address)
{
    ToggleRegistry reg;
    reg.declare(make_int("a.first", 7));
    ToggleHandle<int64_t> const h = reg.handle<int64_t>("a.first");
    for (int i = 0; i < 1000; ++i)
    {
        reg.declare(make_int("b.k" + std::to_string(i), i));
    }
    EXPECT_EQ(h.load(), 7);
}

TEST(ToggleRegistryTest, batch_is_atomic_for_snapshots)
{
    ToggleRegistry reg;
    reg.declare(make_bool("solver.check_cfl"));
    reg.declare(make_int("solver.sub_iterations", 0));

    // A writer flips both keys together; a reader must never see them apart.
    std::atomic<bool> done{false};
    std::atomic<int64_t> torn{0};
    std::thread reader(
        [&]()
        {
            while (!done.load())
            {
                StepSettings const s = StepSettings::take(reg);
                if (s.check_cfl != (s.sub_iterations % 2 == 1))
                {
                    ++torn;
                }
            }
        });
    for (int64_t i = 1; i <= 2000; ++i)
    {
        ToggleBatch const batch(reg);
        reg.set("solver.sub_iterations", i);
        reg.set("solver.check_cfl", i % 2 == 1);
    }
    done = true;
    reader.join();
    EXPECT_EQ(torn.load(), 0);
}

TEST(ToggleRegistryTest, change_carries_old_new_and_layer)
{
    ToggleRegistry reg;
    reg.declare(make_int("a.n", 1));
    std::vector<ToggleChange> seen;
    ToggleWatch const watch = reg.on_change("a.", [&seen](ToggleChange const & c)
                                            { seen.push_back(c); });
    reg.set("a.n", int64_t{5}, ToggleLayer::Session, "--set");
    reg.set("a.n", int64_t{5}, ToggleLayer::Session, "--set");
    ASSERT_EQ(seen.size(), 1U);
    EXPECT_EQ(std::get<int64_t>(seen[0].old_value), 1);
    EXPECT_EQ(std::get<int64_t>(seen[0].new_value), 5);
    EXPECT_EQ(seen[0].layer, ToggleLayer::Session);
    EXPECT_EQ(seen[0].source, "--set");
}

TEST(ToggleRegistryTest, watch_outlives_registry)
{
    ToggleWatch watch;
    {
        ToggleRegistry reg;
        reg.declare(make_bool("a.flag"));
        watch = reg.on_change("a.flag", [](ToggleChange const &) {});
        EXPECT_TRUE(watch.active());
    }
    EXPECT_FALSE(watch.active());
    watch.reset();
}

TEST(ToggleRegistryTest, callback_may_write)
{
    ToggleRegistry reg;
    reg.declare(make_int("a.src", 0));
    reg.declare(make_int("a.dst", 0));
    ToggleWatch const watch = reg.on_change("a.src", [&reg](ToggleChange const & c)
                                            { reg.set("a.dst", std::get<int64_t>(c.new_value) * 2); });
    reg.set("a.src", int64_t{21});
    EXPECT_EQ(reg.get_as<int64_t>("a.dst"), 42);
}

TEST(ToggleRegistryTest, override_is_scoped)
{
    ToggleRegistry reg;
    reg.declare(make_bool("a.flag"));
    {
        ToggleOverride const o(reg, "a.flag", true);
        EXPECT_TRUE(reg.get_as<bool>("a.flag"));
    }
    EXPECT_FALSE(reg.get_as<bool>("a.flag"));
}

TEST(ToggleRegistryTest, override_releases_a_latched_key)
{
    ToggleRegistry reg;
    ToggleSpec spec = make_bool("a.latched");
    spec.mode = ToggleMode::Latched;
    reg.declare(spec);
    {
        ToggleOverride const o(reg, "a.latched", true);
        EXPECT_TRUE(reg.get_as<bool>("a.latched"));
    }
    EXPECT_FALSE(reg.get_as<bool>("a.latched"));
    EXPECT_EQ(reg.explain("a.latched").layer, ToggleLayer::Default);
    // Once latched outside a test, a runtime write still cannot take effect.
    EXPECT_THROW(reg.set("a.latched", true, ToggleLayer::Runtime, "t"), std::invalid_argument);
}

TEST(ToggleRegistryTest, aborted_inner_batch_keeps_the_outer)
{
    ToggleRegistry reg;
    reg.declare(make_int("a.x", 0));
    reg.declare(make_int("a.y", 0));
    std::vector<std::string> fired;
    ToggleWatch const watch = reg.on_change("a.", [&](ToggleChange const & c)
                                            { fired.push_back(c.key); });
    {
        ToggleBatch const outer(reg);
        reg.set("a.x", int64_t{1}, ToggleLayer::Runtime, "t");
        try
        {
            ToggleBatch const inner(reg);
            reg.set("a.y", int64_t{2}, ToggleLayer::Runtime, "t");
            throw std::runtime_error("inner");
        }
        catch (std::runtime_error const &) // NOLINT(bugprone-empty-catch) The abort is what the test checks.
        {
        }
        reg.set("a.x", int64_t{3}, ToggleLayer::Runtime, "t");
        EXPECT_EQ(reg.get_as<int64_t>("a.x"), 0);
    }
    EXPECT_EQ(reg.get_as<int64_t>("a.x"), 3);
    EXPECT_EQ(reg.get_as<int64_t>("a.y"), 0);
    EXPECT_EQ(fired, std::vector<std::string>{"a.x"});
}

} /* end namespace detail */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
