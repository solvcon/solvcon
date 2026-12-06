# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The Agent settings command family: read and change declared settings.

The target is a :class:`solvcon.core.ToggleRegistry`. The agent writes the
runtime layer only, so nothing it sets is saved or outlives the session, and
the registry refuses a key whose declaration excludes that layer.
"""

from . import _command as _cmd


STRING = {"type": "string"}
VALUE = {"type": ["boolean", "integer", "number", "string"],
         "description": "The value, typed as the setting declares it."}

SETTING = {"type": "object",
           "description": "One declared setting and its effective value.",
           "properties": {
               "key": {**STRING, "description": "Dotted key."},
               "value": VALUE,
               "layer": {**STRING,
                         "description": "Layer that set the value."},
               "doc": {**STRING, "description": "What the setting does."}},
           "required": ["key", "value", "layer", "doc"],
           "additionalProperties": False}


def _explain(registry, key):
    try:
        return registry.explain(key)
    except IndexError as exc:
        raise _cmd.CommandError(str(exc)) from None


_command_set = _cmd.CommandSet(
    "Agent settings command",
    "Any single command in the Agent settings schema.")


@_command_set.register
class ListSettings(_cmd.Command):
    op = "list_settings"
    category = "read"
    summary = "List the declared settings under a key prefix."
    arguments = {"prefix": {**STRING, "default": "",
                            "description": "Key prefix, such as 'pilot.'."}}
    optional = ("prefix",)
    returns = {"settings": {"type": "array", "items": SETTING,
                            "description": "Matching settings, by key."}}

    def apply(self, registry, args, ctx):
        out = []
        for key in registry.keys():
            if key.startswith(args["prefix"]):
                ex = registry.explain(key)
                out.append({"key": key, "value": ex["value"],
                            "layer": ex["layer"], "doc": ex["spec"]["doc"]})
        return {"settings": out}


@_command_set.register
class ExplainSetting(_cmd.Command):
    op = "explain_setting"
    category = "read"
    summary = ("Say why a setting has its value: the layer and source that "
               "set it, its default, and its allowed values.")
    arguments = {"key": {**STRING, "description": "Dotted key."}}
    returns = {"key": STRING, "value": VALUE, "layer": STRING,
               "source": STRING, "default": VALUE,
               "choices": {"type": "array", "items": STRING,
                           "description": "Names of a choice, else empty."},
               "doc": STRING}

    def apply(self, registry, args, ctx):
        ex = _explain(registry, args["key"])
        return {"key": ex["key"], "value": ex["value"],
                "layer": ex["layer"], "source": ex["source"],
                "default": ex["default"], "choices": ex["spec"]["choices"],
                "doc": ex["spec"]["doc"]}


@_command_set.register
class SetSetting(_cmd.Command):
    op = "set_setting"
    category = "update"
    summary = ("Set a setting for this session only. It is not saved; the "
               "user saves a preference from the pilot.")
    arguments = {"key": {**STRING, "description": "Dotted key."},
                 "value": VALUE}
    returns = {"key": STRING, "value": VALUE, "layer": STRING}

    def apply(self, registry, args, ctx):
        _explain(registry, args["key"])
        try:
            registry.set(args["key"], args["value"], layer="runtime",
                         source="agent")
        except ValueError as exc:
            raise _cmd.CommandError(str(exc)) from None
        ex = registry.explain(args["key"])
        return {"key": ex["key"], "value": ex["value"], "layer": ex["layer"]}


@_command_set.register
class ResetSetting(_cmd.Command):
    op = "reset_setting"
    category = "delete"
    summary = "Drop the session value the agent set, restoring the one below."
    arguments = {"key": {**STRING, "description": "Dotted key."}}
    returns = {"key": STRING, "value": VALUE, "layer": STRING}

    def apply(self, registry, args, ctx):
        _explain(registry, args["key"])
        try:
            registry.unset(args["key"], layer="runtime")
        except ValueError as exc:
            raise _cmd.CommandError(str(exc)) from None
        ex = registry.explain(args["key"])
        return {"key": ex["key"], "value": ex["value"], "layer": ex["layer"]}


class Executor(_cmd.CommandProcessor):
    """Bind the settings command set to a registry."""

    def __init__(self, registry, validate_results=False, reraise=False):
        super().__init__(registry, _command_set,
                         validate_results=validate_results, reraise=reraise)

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
