"""
CLI commands contributed by splent_feature_lab_sessions.

These commands are auto-discovered by the framework and exposed in the
SPLENT CLI under the ``feature:lab_sessions`` group.

Usage::

    splent feature:lab_sessions hello
"""

import click


@click.command("hello")
def hello():
    """An example command. Replace it with your own."""
    click.echo("  Hello from splent_feature_lab_sessions!")


cli_commands = [hello]
