"""Image viewing utilities."""

from typing import List
from pathlib import Path
from PIL import Image


def view_images_matplotlib(image_paths: List[str]):
    """Display images using matplotlib with navigation."""
    if not image_paths:
        return
    
    try:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        plt.style.use('dark_background')
        current_index = [0]
        fig, ax = plt.subplots(figsize=(12, 8))
        plt.subplots_adjust(bottom=0.15)
        
        def show_image(idx):
            ax.clear()
            img = Image.open(image_paths[idx])
            ax.imshow(img)
            ax.axis('off')
            ax.set_title(
                f"[{idx+1}/{len(image_paths)}] {Path(image_paths[idx]).name}",
                color='white'
            )
            fig.canvas.draw_idle()
        
        def next_img(e=None):
            current_index[0] = (current_index[0] + 1) % len(image_paths)
            show_image(current_index[0])
        
        def prev_img(e=None):
            current_index[0] = (current_index[0] - 1 + len(image_paths)) % len(image_paths)
            show_image(current_index[0])

        fig.canvas.mpl_connect(
            'key_press_event',
            lambda e: next_img() if e.key == 'right' else prev_img() if e.key == 'left' else None
        )
        
        ax_prev = plt.axes([0.3, 0.05, 0.15, 0.05])
        btn_prev = Button(ax_prev, '← Previous')
        ax_next = plt.axes([0.55, 0.05, 0.15, 0.05])
        btn_next = Button(ax_next, 'Next →')
        btn_prev.on_clicked(prev_img)
        btn_next.on_clicked(next_img)
        
        show_image(0)
        plt.show()
        
    except ImportError:
        print("Matplotlib/Pillow not found. pip install matplotlib Pillow")
    except Exception as e:
        print(f"Error displaying images: {e}")


def load_image_for_display(image_path: str) -> Image.Image:
    """Load an image for display in UI."""
    return Image.open(image_path)


def get_image_info(image_path: str) -> dict:
    """Get information about an image."""
    path = Path(image_path)
    img = Image.open(image_path)
    return {
        'name': path.name,
        'size': img.size,
        'format': img.format,
        'mode': img.mode
    }