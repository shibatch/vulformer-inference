#ifndef VULFORMER_PUBLIC_H
#include <vulformer/vulformer.h>
#else
#ifndef VULFORMER_SAMPLER_H
#define VULFORMER_SAMPLER_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct vulformer_sampler vulformer_sampler;
typedef struct vulformer_sampler_chain_params { bool no_perf; } vulformer_sampler_chain_params;
VULFORMER_API vulformer_sampler_chain_params VULFORMER_CALL vulformer_sampler_chain_default_params(void);
VULFORMER_API struct vulformer_sampler * VULFORMER_CALL vulformer_sampler_chain_init(vulformer_sampler_chain_params);
VULFORMER_API void VULFORMER_CALL vulformer_sampler_chain_add(struct vulformer_sampler *, struct vulformer_sampler *);
VULFORMER_API void VULFORMER_CALL vulformer_sampler_free(struct vulformer_sampler *);
VULFORMER_API struct vulformer_sampler * VULFORMER_CALL vulformer_sampler_init_greedy(void);
VULFORMER_API struct vulformer_sampler * VULFORMER_CALL vulformer_sampler_init_dist(uint32_t);
VULFORMER_API struct vulformer_sampler * VULFORMER_CALL vulformer_sampler_init_top_k(int32_t);
VULFORMER_API struct vulformer_sampler * VULFORMER_CALL vulformer_sampler_init_top_p(float, size_t);
VULFORMER_API struct vulformer_sampler * VULFORMER_CALL vulformer_sampler_init_temp(float);
VULFORMER_API vulformer_token VULFORMER_CALL vulformer_sampler_sample(struct vulformer_sampler *, struct vulformer_context *, int32_t);
VULFORMER_API void VULFORMER_CALL vulformer_sampler_accept(struct vulformer_sampler *, vulformer_token);
VULFORMER_API void VULFORMER_CALL vulformer_sampler_reset(struct vulformer_sampler *);
#ifdef __cplusplus
}
#endif
#endif
#endif
