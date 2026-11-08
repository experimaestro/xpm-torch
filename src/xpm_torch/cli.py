"""xpm-torch CLI tools."""

import click

from .cuda_sync import uv_cuda_sync


@click.group()
def main():
    """xpm-torch CLI tools"""


main.add_command(uv_cuda_sync)
