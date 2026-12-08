"""Original-weight loader checks without CUDA/model downloads."""
import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from invoice_ocr.extraction import vlm as backend


class QwenLoaderTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="original-model", revision="a" * 40, offline=True,
                                    device="cuda:0", weights_format="fp16")
        self.config = SimpleNamespace(model_type="qwen2_5_vl", quantization_config=None)
        self.model = SimpleNamespace(dtype="fp16", hf_device_map={"": "cuda:0"},
                                     is_loaded_in_4bit=False, is_loaded_in_8bit=False)
        self.model.eval = Mock(return_value=self.model)
        self.processor = SimpleNamespace(image_processor=SimpleNamespace())
        self.loader = Mock(from_pretrained=Mock(return_value=self.model))
        self.modules = {
            "torch": SimpleNamespace(bfloat16="bf16", float16="fp16", cuda=SimpleNamespace(
                is_available=lambda: True, is_bf16_supported=lambda: True,
                device=lambda value: contextlib.nullcontext())),
            "transformers": SimpleNamespace(AutoConfig=Mock(from_pretrained=Mock(return_value=self.config)),
                AutoProcessor=Mock(from_pretrained=Mock(return_value=self.processor)),
                AutoModelForImageTextToText=self.loader, ),
        }

    def load(self):
        with patch.dict("sys.modules", self.modules):
            return backend.load_model(self.args)

    def test_original_fp16_stays_on_gpu(self):
        self.assertEqual(self.load(), (self.model, self.processor))
        options = self.loader.from_pretrained.call_args.kwargs
        self.assertEqual(options["dtype"], "fp16")
        self.assertEqual(options["device_map"], {"": "cuda:0"})
        self.assertTrue(options["low_cpu_mem_usage"])
        self.assertTrue(options["local_files_only"])
        self.assertNotIn("quantization_config", options)

    def test_qwen_fp16_works_without_bf16_and_caps_vision_pixels(self):
        self.args.weights_format = 'fp16'
        self.args.max_pixels = 802816
        self.config.model_type = 'qwen2_5_vl'
        self.model.dtype = 'fp16'
        self.modules['torch'].cuda.is_bf16_supported = lambda: False
        self.assertEqual(self.load(), (self.model, self.processor))
        self.assertEqual(self.loader.from_pretrained.call_args.kwargs['dtype'], 'fp16')
        options = self.modules['transformers'].AutoProcessor.from_pretrained.call_args.kwargs
        self.assertEqual(options['max_pixels'], 802816)

    def test_quantized_checkpoint_is_rejected_for_original_mode(self):
        self.config.quantization_config = {"load_in_4bit": True}
        with self.assertRaisesRegex(ValueError, "original unquantized"):
            self.load()
        self.loader.from_pretrained.assert_not_called()

    def test_auto_offload_is_rejected(self):
        self.args.device = "auto"
        with self.assertRaisesRegex(ValueError, "explicit cuda"):
            self.load()
        self.loader.from_pretrained.assert_not_called()

    def test_unexpected_cpu_placement_is_rejected(self):
        self.model.hf_device_map = {"some_layer": "cpu"}
        with self.assertRaisesRegex(RuntimeError, "offload"):
            self.load()

    def test_missing_map_uses_actual_parameter_devices(self):
        del self.model.hf_device_map
        self.model.parameters = lambda: iter([SimpleNamespace(device="cuda:0")])
        self.assertEqual(self.load(), (self.model, self.processor))

    def test_missing_map_does_not_hide_cpu_parameters(self):
        del self.model.hf_device_map
        self.model.parameters = lambda: iter([SimpleNamespace(device="cuda:0"), SimpleNamespace(device="cpu")])
        with self.assertRaisesRegex(RuntimeError, "offload"):
            self.load()



class QwenGenerationTests(unittest.TestCase):
    def fake(self, input_length=12):
        class Inputs(dict):
            def to(self, *args, **kwargs):
                return self
        class Output:
            def __getitem__(self, value):
                return [10, 11, 12]
        processor = SimpleNamespace(
            apply_chat_template=Mock(return_value=Inputs(input_ids=SimpleNamespace(shape=(1, input_length)))),
            decode=lambda ids, skip_special_tokens: ('{"items":[]}' if skip_special_tokens else
                '<|channel>thought\n<channel|>{"items":[]}<turn|>'),
        )
        model = SimpleNamespace(device="cuda:0", dtype="fp16", config=SimpleNamespace(model_type="qwen2_5_vl"),
                                generate=Mock(return_value=Output()))
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None),
                                inference_mode=contextlib.nullcontext)
        client = backend.TransformersBackend(SimpleNamespace(max_new_tokens=4096, max_input_tokens=8192))
        client.loaded = model, processor
        return client, processor, model, torch

    def test_qwen_uses_all_images_and_deterministic_generation(self):
        client, processor, model, torch = self.fake()
        with patch.dict("sys.modules", {"torch": torch}):
            response = client.generate(["page1", "page2"], "extract invoice")
        call = processor.apply_chat_template.call_args
        self.assertNotIn("enable_thinking",call.kwargs)
        self.assertEqual(sum(part["type"] == "image" for part in call.args[0][0]["content"]), 2)
        self.assertEqual(response["message"]["content"], '{"items":[]}')
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])

    def test_input_limit_fails_without_dropping_invoice_pages(self):
        client, _, model, torch = self.fake(input_length=9000)
        with patch.dict("sys.modules", {"torch": torch}), self.assertRaisesRegex(ValueError, "no pages were dropped"):
            client.generate(["page1"], "extract")
        model.generate.assert_not_called()

    def test_qwen_json_generation_filters_tokens_without_editing_raw_reply(self):
        client,processor,model,torch=self.fake()
        model.config.model_type='qwen2_5_vl'
        processor.tokenizer=object()
        parser=Mock(return_value='parser')
        config=Mock(return_value='config')
        prefix=Mock(return_value='prefix-function')
        schema={'type':'object','properties':{'items':{'type':'array'}}}
        modules={'torch':torch,
            'lmformatenforcer':SimpleNamespace(JsonSchemaParser=parser),
            'lmformatenforcer.characterlevelparser':SimpleNamespace(CharacterLevelParserConfig=config),
            'lmformatenforcer.integrations.transformers':SimpleNamespace(build_transformers_prefix_allowed_tokens_fn=prefix)}
        with patch.dict('sys.modules',modules):
            reply=client.generate_json(['real-image'],'prompt',schema)
        parser.assert_called_once_with(schema,config='config')
        config.assert_called_once_with(max_json_array_length=4096)
        prefix.assert_called_once_with(processor.tokenizer,'parser')
        self.assertEqual(model.generate.call_args.kwargs['prefix_allowed_tokens_fn'],'prefix-function')
        self.assertEqual(reply['message']['content'],'{"items":[]}')
