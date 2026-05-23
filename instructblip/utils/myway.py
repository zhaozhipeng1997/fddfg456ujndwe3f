def editweight(model, layers, tool="hammer", enhancement_factor=2.0):
    
    if isinstance(layers, int):
        layer_indices = [layers]
    elif isinstance(layers, (list, tuple)):
        layer_indices = layers
    else:
        print(f"Error: layer parameter must be an int or list of ints, got type: {type(layers)}")
        return

    neuron_file = f"InstructBlip_neuron_collections/optimized_{tool}_neurons.json"

    import json

    try:
        with open(neuron_file, 'r') as f:
            neuron_data = json.load(f)

        for LAYER_IDX in layer_indices:
            top_neurons = [neuron["neuron_index"] for neuron in neuron_data if neuron["layer"] == LAYER_IDX]

            if not top_neurons:
                print(f"Warning: in file {neuron_file} did not find layer {LAYER_IDX} neuron info")
                continue

            print(f"From file {neuron_file} read layer {LAYER_IDX} layer {len(top_neurons)} neurons: {top_neurons}")

            for idx in top_neurons:
                model.language_model.model.layers[LAYER_IDX].mlp.gate_proj.weight.data[idx, :] *= enhancement_factor
                if model.language_model.model.layers[LAYER_IDX].mlp.gate_proj.bias is not None:
                    model.language_model.model.layers[LAYER_IDX].mlp.gate_proj.bias.data[idx] *= enhancement_factor

                model.language_model.model.layers[LAYER_IDX].mlp.up_proj.weight.data[idx, :] *= enhancement_factor
                if model.language_model.model.layers[LAYER_IDX].mlp.up_proj.bias is not None:
                    model.language_model.model.layers[LAYER_IDX].mlp.up_proj.bias.data[idx] *= enhancement_factor

            print(f"Layer {LAYER_IDX} layer neuron weights enhanced by {enhancement_factor}x")

    except FileNotFoundError:
        print(f"Error: neuron file not found {neuron_file}")
        return
    except json.JSONDecodeError:
        print(f"Error: file {neuron_file} has invalid format")
        return
    except Exception as e:
        print(f"Error reading neuron file: {e}")
        return

def T5editweight(model, layers, tool="hammer", enhancement_factor=2.0):
    
    if isinstance(layers, int):
        layer_indices = [layers]
    elif isinstance(layers, (list, tuple)):
        layer_indices = layers
    else:
        print(f"Error: layer parameter must be an int or list of ints, got type: {type(layers)}")
        return

    neuron_file = f"InstructBlipt5_neuron_collections/optimized_{tool}_neurons.json"

    import json

    try:
        with open(neuron_file, 'r') as f:
            neuron_data = json.load(f)

        for LAYER_IDX in layer_indices:
            top_neurons = [neuron["neuron_index"] for neuron in neuron_data if neuron["layer"] == LAYER_IDX]

            if not top_neurons:
                print(f"Warning: in file {neuron_file} did not find layer {LAYER_IDX} neuron info")
                continue

            print(f"From file {neuron_file} read layer {LAYER_IDX} layer {len(top_neurons)} neurons: {top_neurons}")

            for idx in top_neurons:
                encoder_layer = model.language_model.encoder.block[LAYER_IDX]

                if hasattr(encoder_layer.layer[1], 'DenseReluDense'):
                    densenet = encoder_layer.layer[1].DenseReluDense
                    if hasattr(densenet, 'wi_0') and densenet.wi_0.weight is not None:
                        densenet.wi_0.weight.data[idx, :] *= enhancement_factor
                    if hasattr(densenet, 'wi_0') and densenet.wi_0.bias is not None:
                        densenet.wi_0.bias.data[idx] *= enhancement_factor

                    if hasattr(densenet, 'wi_1') and densenet.wi_1.weight is not None:
                        densenet.wi_1.weight.data[idx, :] *= enhancement_factor
                    if hasattr(densenet, 'wi_1') and densenet.wi_1.bias is not None:
                        densenet.wi_1.bias.data[idx] *= enhancement_factor

                    if hasattr(densenet, 'wo') and densenet.wo.weight is not None:
                        densenet.wo.weight.data[:, idx] *= enhancement_factor
                    if hasattr(densenet, 'wo') and densenet.wo.bias is not None:
                        pass

            print(f"Layer {LAYER_IDX} layer neuron weights enhanced by {enhancement_factor}x")

    except FileNotFoundError:
        print(f"Error: neuron file not found {neuron_file}")
        return
    except json.JSONDecodeError:
        print(f"Error: file {neuron_file} has invalid format")
        return
    except Exception as e:
        print(f"Error reading neuron file: {e}")
        print(f"Error details: {str(e)}")
        return
