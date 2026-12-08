"""Qwen vision-language adapter for cloud GPU inference and constrained JSON."""
import re
import time


def load_model(args):
    import torch
    from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle/Colab CUDA GPU')
    if not re.fullmatch(r'cuda:\d+',args.device):
        raise ValueError('Use explicit cuda:N; CPU/disk offload is not enabled')
    if getattr(args,'weights_format','fp16')!='fp16':
        raise ValueError('The demo uses original FP16 weights')
    common={'local_files_only':args.offline,'revision':args.revision}
    config=AutoConfig.from_pretrained(args.model,**common)
    if config.model_type not in ('qwen2_5_vl','qwen2_vl'):
        raise ValueError('The demo supports Qwen VL checkpoints')
    if getattr(config,'quantization_config',None):
        raise ValueError('Use original unquantized Qwen weights')
    print(f'Loading {args.model}, FP16 on {args.device}...',flush=True)
    model=AutoModelForImageTextToText.from_pretrained(args.model,config=config,dtype=torch.float16,
        device_map={'':args.device},attn_implementation='sdpa',low_cpu_mem_usage=True,**common).eval()
    if getattr(model,'is_loaded_in_4bit',False) or getattr(model,'is_loaded_in_8bit',False):
        raise RuntimeError('Expected original FP16 weights')
    mapping=getattr(model,'hf_device_map',None)
    devices=({str(v) for v in mapping.values()} if mapping else {str(p.device) for p in model.parameters()})
    if not devices or any(not (d.startswith('cuda') or d.isdigit()) for d in devices):
        raise RuntimeError('CPU/disk offload was detected')
    if model.dtype!=torch.float16: raise RuntimeError('Expected FP16 model dtype')
    processor=AutoProcessor.from_pretrained(args.model,min_pixels=256*28*28,
        max_pixels=getattr(args,'max_pixels',1024*28*28),**common)
    print('Model loaded; placement: '+str(mapping or sorted(devices)),flush=True)
    return model,processor


class TransformersBackend:
    def __init__(self,args,*,model_loader=load_model):
        self.args=args;self.model_loader=model_loader;self.loaded=None
        self.structured_output=getattr(args,'structured_output',False) is True

    def check_model(self):
        if self.loaded is None: self.loaded=self.model_loader(self.args)
        return {'digest':self.args.revision}

    def generate_json(self,frames,prompt,schema):
        return self.generate(frames,prompt,schema=schema)

    def generate(self,frames,prompt,*,schema=None):
        import torch
        if self.loaded is None: self.check_model()
        model,processor=self.loaded
        content=[]
        for index,frame in enumerate(frames,1):
            content.extend([{'type':'text','text':f'Invoice image {index}/{len(frames)}:'},
                            {'type':'image','image':frame}])
        content.append({'type':'text','text':prompt})
        inputs=output=None
        try:
            inputs=processor.apply_chat_template([{'role':'user','content':content}],tokenize=True,
                add_generation_prompt=True,return_dict=True,return_tensors='pt').to(model.device)
            maximum=getattr(self.args,'max_input_tokens',None)
            if maximum and inputs['input_ids'].shape[-1]>maximum:
                raise ValueError(f'Invoice input exceeds {maximum} tokens; no pages were dropped')
            generation={}
            if schema is not None:
                from lmformatenforcer import JsonSchemaParser
                from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig
                from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
                generation['prefix_allowed_tokens_fn']=build_transformers_prefix_allowed_tokens_fn(
                    processor.tokenizer,JsonSchemaParser(schema,config=CharacterLevelParserConfig(
                        max_json_array_length=self.args.max_new_tokens)))
            torch.cuda.synchronize();started=time.perf_counter()
            with torch.inference_mode():
                output=model.generate(**inputs,max_new_tokens=self.args.max_new_tokens,do_sample=False,**generation)
            torch.cuda.synchronize()
            elapsed=round(time.perf_counter()-started,3)
            ids=output[0,inputs['input_ids'].shape[1]:]
            return {'done':True,'done_reason':'length' if len(ids)>=self.args.max_new_tokens else 'stop',
                    'eval_count':len(ids),'message':{'content':processor.decode(ids,skip_special_tokens=True)},
                    'inference_seconds':elapsed}
        finally:
            del inputs,output
            torch.cuda.empty_cache()
