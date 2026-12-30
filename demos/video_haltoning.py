import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from halftoning.haftone import rgb2halftone
    import imageio.v3 as iio
    from skimage.util import img_as_float
    import numpy as np

    return iio, img_as_float, mo, np, rgb2halftone


@app.cell(hide_code=True)
def _(iio, mo, np):
    #Halftoning Params
    tile_size = mo.ui.slider(3,15,value = 7, label = "Tile Size for halftoning")
    anisotropy = mo.ui.switch(label="Plot Ellipses")
    angle = mo.ui.slider(0, 2 * np.pi,0.01, value = 3,label="Relative angle between colors")

    # Webcam Controls
    start_recording = mo.ui.switch(label="Record")
    refresh = mo.ui.refresh(options=list(np.linspace(0.2,0.7,6)),default_interval=0.2)
    stream = iio.imiter("<video0>")
    mo.vstack([
        tile_size,
        angle,
        anisotropy,
        mo.hstack([start_recording,refresh])
    ])
    return angle, anisotropy, refresh, start_recording, stream, tile_size


@app.cell(hide_code=True)
def _(
    angle,
    anisotropy,
    img_as_float,
    mo,
    refresh,
    rgb2halftone,
    start_recording,
    stream,
    tile_size,
):
    mo.stop(not start_recording.value)
    refresh.value

    try:
        frame = next(stream)
        # Display the frame (e.g., using mo.image or matplotlib)
        display_frame = mo.image(
            rgb2halftone(
                img_as_float(frame),
                tile_side=tile_size.value,
                anisotropic=anisotropy.value,
                max_ratio=1 if anisotropy.value else 0.5,
                angle=angle.value
            )
        )
    except StopIteration:
        display_frame = mo.md("Stream ended.")

    display_frame


if __name__ == "__main__":
    app.run()
