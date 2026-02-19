import torch
import gradio as gr
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

MODEL_ID = "runwayml/stable-diffusion-v1-5"

print("Loading AKRITI AI (CPU Demo Model)...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

pipe = pipe.to("cpu")
pipe.enable_attention_slicing()

print("Model loaded successfully.")

def generate_image(prompt, negative_prompt, steps, guidance):

    if prompt.strip() == "":
        return None

    base_prompt = (
        "masterpiece, best quality, ultra detailed, ultra realistic, 8k, "
        "cinematic photograph, professional photography, shallow depth of field, "
        "sharp focus, film lighting, dramatic lighting, high contrast, "
    )

    final_prompt = base_prompt + prompt

    default_negative = (
        "nsfw, nude, naked, sexual, erotic, porn, "
        "low quality, worst quality, blurry, jpeg artifacts, watermark, signature, "
        "bad anatomy, bad hands, extra fingers, missing fingers, deformed face, "
        "disfigured, ugly, duplicate, morbid, mutilated, extra limbs, poorly drawn face, "
        "bad proportions, long neck, cross eye, mutated, oversaturated, overexposed"
    )

    if negative_prompt.strip().strip() != "":
        final_negative = default_negative + ", " + negative_prompt
    else:
        final_negative = default_negative

    image = pipe(
        prompt=final_prompt,
        negative_prompt=final_negative,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        height=512,
        width=512
    ).images[0]

    return image

with gr.Blocks(title="AKRITI AI — Shape Your Ideas") as demo:

    gr.Markdown("""
    # 🎨 AKRITI AI  
    ### Shape Your Ideas — Arkay's Imagination Engine  
    _Text to Image Generation (Free CPU Demo Version)_
    """)

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", placeholder="A cinematic photo of a tiger in a cyberpunk Kerala street...")
            negative_prompt = gr.Textbox(
                label="Additional Negative Prompt (Optional)",
                placeholder="Things you don't want in image..."
            )

            steps = gr.Slider(15, 30, value=22, step=1, label="Quality Steps (More = Slower)")
            guidance = gr.Slider(5, 10, value=7, step=0.5, label="Prompt Strength")

            generate_btn = gr.Button("🚀 Generate Image")

        with gr.Column():
            output = gr.Image(label="Generated Image", height=512)

    generate_btn.click(
        fn=generate_image,
        inputs=[prompt, negative_prompt, steps, guidance],
        outputs=output
    )

    gr.Markdown("""
    ---
    ⚠️ This runs on **free CPU**. Generation may take **2–5 minutes**.  
    GPU version will be much faster and higher quality in future.
    """)

if __name__ == "__main__":
    demo.launch()
