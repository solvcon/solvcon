/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <gtest/gtest.h>

#ifdef Py_PYTHON_H
#error "Python.h should not be included."
#endif

#include <solvcon/toggle/registry.hpp>

#include <string>
#include <vector>

namespace solvcon
{

namespace detail
{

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

TEST(ToggleRegistryTest, snapshot_reads_values)
{
    ToggleRegistry reg;
    reg.declare(make_bool("solver.check_cfl"));
    reg.declare(make_int("solver.sub_iterations", 0));
    reg.set("solver.check_cfl", true);
    reg.set("solver.sub_iterations", int64_t{3});
    StepSettings const s = StepSettings::take(reg);
    EXPECT_TRUE(s.check_cfl);
    EXPECT_EQ(s.sub_iterations, 3);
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

} /* end namespace detail */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
