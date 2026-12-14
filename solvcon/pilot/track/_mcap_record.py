# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


"""
The plain records the MCAP widgets show, and the reads that build them.
The widgets take a record and never the reader, so a read can run where
the reader lives and hand only its result to the Qt thread.
"""

import dataclasses

from ...track import mcap

__all__ = [
    "SummaryRecord",
    "TopicRecord",
    "TopicReadError",
    "read_summary",
    "read_topic",
]


@dataclasses.dataclass(frozen=True)
class SummaryRecord:
    """What a recording gives without decoding a message.

    ``time_range`` and ``message_count`` are ``None`` for a file without
    statistics. ``topics`` holds the ``(topic, count, type)`` rows in file
    order, with a ``None`` count for the same reason.
    """

    path: str
    size: int
    time_range: tuple | None
    message_count: int | None
    topics: list


@dataclasses.dataclass(frozen=True)
class TopicRecord:
    """Every scalar leaf of one topic, decoded.

    ``type_name`` is "" for a topic without a schema. ``time_range`` is that
    of the file, not of the topic.
    """

    topic: str
    type_name: str
    plan: mcap.DecodePlan = dataclasses.field(repr=False)
    extraction: mcap.Extraction = dataclasses.field(repr=False)
    time_range: tuple | None


class TopicReadError(mcap.McapError):
    """Report a topic the decoder cannot read.

    ``type_name`` is "" when the failure came before the schema was known.
    """

    def __init__(self, topic, type_name, message):
        super().__init__(message)
        self.topic = topic
        self.type_name = type_name


def topic_rows(reader):
    """Return the ``(topic, count, type)`` rows in file order.

    Channels that share a topic make one row, because the count already
    covers the topic as a whole. The row takes the type of the first such
    channel.
    """
    counts = reader.message_counts()
    rows = {}
    for channel in reader.channels():
        if channel.topic not in rows:
            schema = reader.schema_of(channel)
            rows[channel.topic] = "" if schema is None else schema.name
    return [(topic, None if counts is None else counts[topic], type_)
            for topic, type_ in rows.items()]


def read_summary(reader):
    """Return the :class:`SummaryRecord` of the recording."""
    return SummaryRecord(
        path=reader.path, size=reader.size, time_range=reader.time_range(),
        message_count=reader.message_count(), topics=topic_rows(reader))


def read_topic(reader, topic):
    """Return the :class:`TopicRecord` of ``topic``.

    :raise TopicReadError: when the decoder cannot read the topic.
    """
    type_name, plan = "", None
    try:
        schema = reader.schema(topic)
        if schema is not None:
            type_name = schema.name
            plan = mcap.DecodePlan(schema)

        # Without a schema there is no plan, and the reader says so.
        # TODO: the extraction is not paged, so it can be huge.
        extraction = reader.extract(topic, plan)
    except mcap.McapError as error:
        raise TopicReadError(topic, type_name, str(error)) from error

    return TopicRecord(topic=topic, type_name=type_name, plan=plan,
                       extraction=extraction, time_range=reader.time_range())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
