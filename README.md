# Neural Style Transfer Project

This project implements Neural Style Transfer using PyTorch, allowing you to apply the artistic style of one image to the content of another. The project includes a Python script and sample images.

## Project Structure

- `neural_style_transfer.py`: Main Python script for style transfer.
- `images/`: Directory containing source images.
  - `content_city.jpg`: The content image (Tubingen).
  - `style_starry_night.jpg`: Van Gogh's "Starry Night" style.
  - `style_wave.jpg`: Hokusai's "Great Wave" style.
- `output_starry.jpg`: Result of applying Starry Night style to the city.
- `output_wave.jpg`: Result of applying Great Wave style to the city.
- `requirements.txt`: Python dependencies.

## Usage

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Script:**
    This script is pre-configured to check for the standard content and style images in the `images/` directory. If the output images already exist, it will skip generation to save time.
    ```bash
    python neural_style_transfer.py
    ```

    To use your own images, you can modify the `style_transfer` function calls in the script or use the function directly in your own code:
    ```python
    from neural_style_transfer import style_transfer
    
    style_transfer('my_photo.jpg', 'my_style.jpg', 'my_output.jpg')
    ```

## Outputs

The project comes with two generated examples:
*   **Starry Night Transfer:** `output_starry.jpg`
*   **Great Wave Transfer:** `output_wave.jpg`

## License

Based on the algorithm by Gatys et al. (2015).
