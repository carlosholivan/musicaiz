# Publish the demo

It needs musicaiz 0.8.0 in PyPI. The first two steps are only for the first time:

1. Create a token of Hugging Face with permission to write: [new token](https://huggingface.co/settings/tokens/new?tokenType=write).
2. Save it in the repository as a secret with the name `HF_TOKEN`: [new secret](https://github.com/carlosholivan/musicaiz/settings/secrets/actions/new).
3. Open [the workflow](https://github.com/carlosholivan/musicaiz/actions/workflows/demo.yml) and press **Run workflow**.

The last line of the workflow is the address of the Space. The Space takes some minutes to install everything the first time. To update it, only repeat step 3.

Creating a Space with Gradio needs [an account of Hugging Face](https://huggingface.co/docs/hub/spaces-overview) that is PRO, or that is older than 30 days and has its
email verified. With the second one, the Space runs in ZeroGPU, that is free. The workflow tries both. The demo never uses a GPU.
