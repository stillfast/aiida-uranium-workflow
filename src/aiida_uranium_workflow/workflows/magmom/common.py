"""Magnetism reports from the backend child parsers."""

import logging

from aiida import orm
from aiida_uranium_workflow.utils.report.schema import GatherResult


def magnetic_report(child_pks, backend, parser, legacy, configs=None):
    """Keep the legacy reader available for older plugin outputs."""
    labels = configs.get_list() if configs is not None else None
    try:
        children = []
        for index, pk in enumerate(child_pks.get_list()):
            record = parser.parse(orm.load_node(pk))
            if labels is not None:
                label = labels[index].get("label") if index < len(labels) else None
                record.data["config_labels"] = str(label or f"case{index}")
            children.append(record)
        return orm.Dict(dict=GatherResult(backend=backend, children=children).to_dict())
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "%s magmom parser failed, using legacy output: %s", backend, exc
        )
        return legacy(child_pks) if configs is None else legacy(child_pks, configs)
