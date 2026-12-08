"""Static input storage for repeated inference on the local accelerator."""
import torch


class InferenceGraph:
    """Capture a single shape and keep both its input and output storage alive."""
    def __init__(self, function, inputs):
        self.inputs = tuple(x.clone() for x in inputs)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                function(*self.inputs)
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = function(*self.inputs)

    def __call__(self, *inputs):
        for buffer, tensor in zip(self.inputs, inputs):
            buffer.copy_(tensor)
        self.graph.replay()
        return self.output
