#!/bin/bash

for pop in 1; do
    for seed in {1..5}; do
        # Free market
        # python -m jax_v2.experiment -s $seed -ps $pop -t 5000000 -a 4 -e 6 -w -g -wg 50-v2-$pop --init_learned_skills --eval_runs 10;
        
        # RL Tax
        python -m jax_v2.experiment -s $seed -ps $pop -t 5000000 -a 4 -e 6 -w -wg 50-v2-$pop --init_learned_skills --eval_runs 10;
        
        # Indonesian Tax
        # python -m jax_v2.experiment -s $seed -ps $pop -t 5000000 -a 4 -e 6 -w -wg 50-final-$pop --init_learned_skills --eval_runs 10;

        # Communism
        # python -m jax_v2.experiment -s $seed -ps $pop -t 5000000 -a 4 -e 6 -w -wg 50-final-$pop --init_learned_skills --eval_runs 10;
    done
done
