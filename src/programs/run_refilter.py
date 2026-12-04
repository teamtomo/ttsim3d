"""Apply a radial envelope to an existing simulated map."""

from typing import Optional

import click

from ttsim3d.envelope import load_envelope, refilter_mrc


@click.command()
@click.option(
    "--input-mrc",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help=(
        "Map simulated without dose weighting, e.g. by "
        "'ttsim3d-cli --apply-dose-weighting False'."
    ),
)
@click.option(
    "--output-mrc",
    type=click.Path(dir_okay=False),
    required=True,
    help="File path to save the filtered map. It gets the input's voxel size.",
)
@click.option(
    "--envelope-filepath",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help=(
        "Radial envelope file: a CSV with the header 'frequency,envelope' "
        "(frequency in 1/A, from 0) and '#' comment lines, such as the template "
        "envelope RIPPLE writes. It is linearly interpolated at each voxel's "
        "spatial frequency."
    ),
)
@click.option(
    "--pixel-spacing",
    type=float,
    default=None,
    help="Voxel size of the input map in Angstroms. Default: read from its header.",
)
@click.option(
    "--device",
    type=str,
    default="cpu",
    help=(
        "Device for the FFTs, e.g. 'cpu' or 'cuda:0' (or '0'). The default is 'cpu'."
    ),
)
def refilter_cli(
    input_mrc: str,
    output_mrc: str,
    envelope_filepath: str,
    pixel_spacing: Optional[float],
    device: str,
) -> None:
    """Apply a radial envelope to a map simulated without dose weighting.

    This is the same filter as 'ttsim3d-cli --dose-filter-modify-signal matched
    --envelope-filepath ...', so a template can follow a new envelope without
    being simulated again.
    """
    try:
        envelope = load_envelope(envelope_filepath)
    except ValueError as err:
        raise click.BadParameter(str(err), param_hint="'--envelope-filepath'") from err

    refilter_mrc(
        input_mrc=input_mrc,
        output_mrc=output_mrc,
        envelope=envelope,
        pixel_spacing=pixel_spacing,
        device=device,
    )
    click.echo(f"Wrote {output_mrc}")


if __name__ == "__main__":
    refilter_cli()
