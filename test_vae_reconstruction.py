import sys
import os

# Add hy3dshape to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'hy3dshape'))

import torch
import trimesh
import numpy as np
from hy3dshape.models.autoencoders import ShapeVAE
from hy3dshape.surface_loaders import SharpEdgeSurfaceLoader
from hy3dshape.pipelines import export_to_trimesh

def run_vae_reconstruction(input_path, output_path):
    print(f"Loading VAE model...")
    try:
        # Load VAE model
        vae = ShapeVAE.from_pretrained(
            'tencent/Hunyuan3D-2.1',
            use_safetensors=False,
            variant='fp16',
        ).to('cuda')
        vae.eval()
    except Exception as e:
        print(f"Error loading VAE: {e}")
        return

    print(f"Processing mesh: {input_path}")
    # Initialize loader
    loader = SharpEdgeSurfaceLoader(
        num_sharp_points=0,
        num_uniform_points=81920,
    )

    try:
        surface = loader(input_path).to('cuda', dtype=torch.float16)
    except Exception as e:
        print(f"Error loading mesh or processing surface: {e}")
        import traceback
        traceback.print_exc()
        return

    print(f"Surface shape: {surface.shape}")
    sys.stdout.flush()

    # Encode and Decode
    try:
        with torch.no_grad():
            print("Encoding...", flush=True)
            latents = vae.encode(surface)
            print(f"Latents type: {type(latents)}")
            if hasattr(latents, 'mean'):
                if callable(latents.mean):
                    print("latents.mean is callable")
                else:
                    print(f"Latents Mean shape: {latents.mean.shape}")
            elif isinstance(latents, torch.Tensor):
                print(f"Latents shape: {latents.shape}")
            sys.stdout.flush()
            
            print("Decoding...", flush=True)
            decoded_latents = vae.decode(latents)
            
            print("Generating Mesh from Decoded Latents (Resolution 128)...", flush=True)
            mesh_out = vae.latents2mesh(
                decoded_latents,
                output_type='trimesh',
                bounds=1.01,
                mc_level=0.0,
                num_chunks=10000,
                octree_resolution=128, # Lower resolution for speed
                mc_algo='mc',
                enable_pbar=False # Disable pbar to avoid terminal spam/issues
            )
            print("Mesh generated.", flush=True)
            
            # Convert to trimesh objects
            mesh_out = export_to_trimesh(mesh_out)
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return

    # Save output
    if isinstance(mesh_out, list):
        mesh_out = mesh_out[0]
        
    print(f"Saving reconstruction to {output_path}")
    try:
        mesh_out.export(output_path)
        print("Done.")
    except Exception as e:
        print(f"Error saving mesh: {e}")

if __name__ == "__main__":
    input_file = "Tiangong1.stl"
    output_file = "Tiangong1_reconstructed.obj"
    
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found locally.")
    else:
        run_vae_reconstruction(input_file, output_file)
