import os

EXPERIENCE_GUIDANCE = """## Common Pitfalls (from previous optimization attempts)

The following are frequently observed failure patterns from prior kernel optimization runs. **Avoid** these patterns in your implementation:

{experience_guidance}

"""

HARDWARE_INFORMATION = """## Hardware Information

Here is some information about the underlying hardware that you should keep in mind:

- The GPU that will run the kernel is NVIDIA {gpu_name}, {gpu_architecture} architecture.

"""

def generate_experience_guidance_prompt(experience_guidance_path: str, threshold: int=2) -> str:
    """
    threshold: the threshold of the experience guidance, if the experience guidance is less than the threshold, it will not be included in the experience guidance

    Lines starting with "#!" are a header that replaces EXPERIENCE_GUIDANCE. The static
    documentation control needs this: its entries are API signatures, not observed
    failures, and reusing the "failure patterns from prior runs" wording would both
    misdescribe the file and hand the control the very framing the ablation is testing.
    Files without a "#!" line are unaffected.
    """
    if experience_guidance_path is None or not os.path.exists(experience_guidance_path):
        return ""
    with open(experience_guidance_path, "r") as f:
        lines = f.readlines()
        header, experience_guidance_content = [], []
        for line in lines:
            if line.startswith("#!"):
                header.append(line[2:].rstrip("\n").lstrip(" "))
                continue
            line = line.strip()
            if not line or "||" not in line:
                continue
            if float(line.split("||")[1]) < threshold:
                continue
            experience_guidance_content.append(line.split("||")[0])
        experience_guidance_content = "\n".join(experience_guidance_content)
    if header:
        return "\n".join(header) + "\n\n" + experience_guidance_content + "\n\n"
    return EXPERIENCE_GUIDANCE.format(experience_guidance=experience_guidance_content)

def generate_hardware_information_prompt(gpu_name: str, gpu_architecture: str) -> str:
    if gpu_name is None or gpu_architecture is None:
        return ""
    return HARDWARE_INFORMATION.format(gpu_name=gpu_name, gpu_architecture=gpu_architecture)