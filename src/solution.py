# Beyza Nur Deniz - 2021400285
# Salih Can Erer - 2022400174

# mpiexec -n 5 python3 solution.py --pattern 1 --text test_cases/text_1.txt --vocab test_cases/vocab_1.txt --stopwords test_cases/stopwords_1.txt

import string
import argparse
from mpi4py import MPI

# methods to load data
def load_sentences(text_path):
    sentences: list[str] = []
    with open(text_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sentences.append(line)
    return sentences

def load_vocab(vocab_path):
    vocab: set[str] = set()
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            word = line.strip().lower()
            if not word:
                continue
            vocab.add(word)
    return vocab

def load_stopwords(stopwords_path):
    stopwords: set[str] = set()
    with open(stopwords_path, "r", encoding="utf-8") as f:
        for line in f:
            word = line.strip().lower()
            if not word:
                continue
            stopwords.add(word)
    return stopwords

# preprocessing
def preprocess_sentence(sentence, stopwords):
    s = sentence.lower()
    # removes the punctuation, replaces them with space e.g. can't -> can t
    translator = str.maketrans({ch: "" for ch in string.punctuation})
    s = s.translate(translator)
    tokens = s.split()
    # remove the stopwords via list comprehension
    filtered_tokens = [tok for tok in tokens if tok not in stopwords]
    return filtered_tokens

# compute term frequency
def compute_tf(sentences, vocab, stopwords):
    # init with zeros
    tf = {w: 0 for w in vocab}
    # iterate sentences and increment when came across
    for sentence in sentences:
        tokens = preprocess_sentence(sentence, stopwords)
        for tok in tokens:
            if tok in vocab:
                tf[tok] += 1
    return tf

# compute document frequency
def compute_df(sentences, vocab, stopwords):
    # init with zeros again
    df = {w: 0 for w in vocab}
    # iterate sentences and increment only once per sentence
    for sentence in sentences:
        tokens = preprocess_sentence(sentence, stopwords)
        unique_vocab_tokens = {tok for tok in tokens if tok in vocab}
        for w in unique_vocab_tokens:
            df[w] += 1
    return df

# compute term frequency from tokenized sentences
def compute_tf_from_tokens(tokenized_sentences, vocab):
    # init with zeros
    tf = {w: 0 for w in vocab}
    # iterate sentences and increment when came across
    for tokens in tokenized_sentences:
        for tok in tokens:
            if tok in vocab:
                tf[tok] += 1
    return tf

# compute document frequency from tokenized sentences
def compute_df_from_tokens(tokenized_sentences, vocab):
    # init with zeros
    df = {w: 0 for w in vocab}
    # iterate sentences and increment once per sentence
    for tokens in tokenized_sentences:
        unique_vocab_tokens = {tok for tok in tokens if tok in vocab}
        for w in unique_vocab_tokens:
            df[w] += 1
    return df

# argument parser
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--text", required=True, help="text file path")
    parser.add_argument("--vocab", required=True, help="vocab file path")
    parser.add_argument("--stopwords", required=True, help="stopwords file path")
    parser.add_argument(
        "--pattern",
        required=True,
        type=int,
        choices=[1, 2, 3, 4],
        help="parallelization pattern to run (1, 2, 3, or 4)",
    )

    return parser.parse_args()

# utility to split a list into n_chunks chunks
def split_into_chunks(items, n_chunks):
    length = len(items)

    if length == 0:
        return [[] for _ in range(n_chunks)]
    
    base = length // n_chunks
    remainder = length % n_chunks

    chunks: list[list] = []
    start = 0
    # create chunks with nearly equal sizes
    for i in range(n_chunks):
        size_i = base + (1 if i < remainder else 0)
        end = start + size_i
        chunks.append(items[start:end])
        start = end
    return chunks

# utility to get dynamic chunks based on divisor rule
def get_dynamic_chunks(items, divisor=10):
    total = len(items)
    if total == 0:
        return []

    # choose a smaller task size so we have more, finer-grained chunks when total is large
    chunk_size = max(1, int(total / divisor))
    n_chunks = (total + chunk_size - 1) // chunk_size
    
    return split_into_chunks(items, n_chunks)

# pattern 1: End-to-End Processing in Worker Processes
def run_pattern_1(comm, rank, size, config):
    num_workers = size - 1
    if rank == 0:
        # load all data on the manager
        text_path = config["text_path"]
        vocab_path = config["vocab_path"]
        stopwords_path = config["stopwords_path"]

        sentences = load_sentences(text_path)
        vocab = load_vocab(vocab_path)
        stopwords = load_stopwords(stopwords_path)

        chunks = split_into_chunks(sentences, num_workers)

        # send payload to each worker
        # each worker gets its own chunk + the same vocab/stopwords
        worker_rank = 1
        for chunk in chunks:
            payload = {
                "chunk": chunk,
                "vocab": vocab,
                "stopwords": stopwords,
            }
            comm.send(payload, dest=worker_rank, tag=1)
            worker_rank += 1

        # initialize global tf with zeros
        global_tf = {w: 0 for w in vocab}

        # collect partial tf from each worker and merge
        for worker_rank in range(1, size):
            partial_tf = comm.recv(source=worker_rank, tag=2)

            # merge dictionaries by summing counts
            for w, cnt in partial_tf.items():
                global_tf[w] += cnt

        # print final tf (only words with positive count)
        # sorted by word for deterministic output
        for w in sorted(global_tf.keys()):
            if global_tf[w] > 0:
                print(f"{w} {global_tf[w]}")

    else:
        # worker side: receive payload from manager
        payload = comm.recv(source=0, tag=1)

        chunk = payload["chunk"]
        vocab = payload["vocab"]
        stopwords = payload["stopwords"]

        # compute tf on our local chunk
        local_tf = compute_tf(chunk, vocab, stopwords)

        # send result back to manager
        comm.send(local_tf, dest=0, tag=2)

# pattern 2: Linear Pipeline
def run_pattern_2(comm, rank, size, config):
    if size != 5:
        if rank == 0:
            print("Pattern 2 requires exactly 5 processes (1 manager + 4 workers).")
        return

    MANAGER = 0
    STAGE1 = 1  # lowercase
    STAGE2 = 2  # punctuation removal
    STAGE3 = 3  # stopword removal
    STAGE4 = 4  # TF counting

    TAG_MGR_TO_1 = 10
    TAG_1_TO_2 = 11
    TAG_2_TO_3 = 12
    TAG_3_TO_4 = 13
    TAG_4_TO_MGR = 14
    TAG_STOPWORDS = 20
    TAG_VOCAB = 21

    if rank == MANAGER:
        # load data on manager
        text_path = config["text_path"]
        vocab_path = config["vocab_path"]
        stopwords_path = config["stopwords_path"]

        sentences = load_sentences(text_path)
        vocab = load_vocab(vocab_path)
        stopwords = load_stopwords(stopwords_path)

        # send stopwords to stage 3 and vocab to stage 4
        comm.send(stopwords, dest=STAGE3, tag=TAG_STOPWORDS)
        comm.send(vocab, dest=STAGE4, tag=TAG_VOCAB)

        # we chose 10 as the divisor.
        chunks = get_dynamic_chunks(sentences, divisor=10)

        # send each chunk to stage 1
        for chunk in chunks:
            comm.send(chunk, dest=STAGE1, tag=TAG_MGR_TO_1)

        # send termination signal to stage 1 (None means no more work)
        comm.send(None, dest=STAGE1, tag=TAG_MGR_TO_1)

        # receive final tf from stage 4
        final_tf = comm.recv(source=STAGE4, tag=TAG_4_TO_MGR)

        # print only words with positive count, sorted by word
        for w in sorted(final_tf.keys()):
            if final_tf[w] > 0:
                print(f"{w} {final_tf[w]}")

    elif rank == STAGE1:
        # stage 1: lowercase
        while True:
            chunk = comm.recv(source=MANAGER, tag=TAG_MGR_TO_1)
            if chunk is None:
                comm.send(None, dest=STAGE2, tag=TAG_1_TO_2)
                break
            lowered_chunk = [s.lower() for s in chunk]
            comm.send(lowered_chunk, dest=STAGE2, tag=TAG_1_TO_2)

    elif rank == STAGE2:
        # stage 2: punctuation removal
        translator = str.maketrans({ch: " " for ch in string.punctuation})
        while True:
            chunk = comm.recv(source=STAGE1, tag=TAG_1_TO_2)
            if chunk is None:
                comm.send(None, dest=STAGE3, tag=TAG_2_TO_3)
                break
            no_punc_chunk = [s.translate(translator) for s in chunk]
            comm.send(no_punc_chunk, dest=STAGE3, tag=TAG_2_TO_3)

    elif rank == STAGE3:
        # stage 3: stopword removal (needs stopwords)
        stopwords = comm.recv(source=MANAGER, tag=TAG_STOPWORDS)
        while True:
            chunk = comm.recv(source=STAGE2, tag=TAG_2_TO_3)
            if chunk is None:
                comm.send(None, dest=STAGE4, tag=TAG_3_TO_4)
                break
            tokenized_chunk = []
            for s in chunk:
                tokens = s.split()
                filtered = [tok for tok in tokens if tok not in stopwords]
                tokenized_chunk.append(filtered)
            comm.send(tokenized_chunk, dest=STAGE4, tag=TAG_3_TO_4)

    elif rank == STAGE4:
        # stage 4: TF counting (needs vocab)
        vocab = comm.recv(source=MANAGER, tag=TAG_VOCAB)
        tf = {w: 0 for w in vocab}
        while True:
            tokenized_chunk = comm.recv(source=STAGE3, tag=TAG_3_TO_4)
            if tokenized_chunk is None:
                comm.send(tf, dest=MANAGER, tag=TAG_4_TO_MGR)
                break
            for tokens in tokenized_chunk:
                for tok in tokens:
                    if tok in vocab:
                        tf[tok] += 1

# pattern 3: Parallel Pipelines (Multiple Independent Pipelines)
def run_pattern_3(comm, rank, size, config):
    num_workers = size - 1

    # num_workers must be divisible by 4
    if num_workers % 4 != 0:
        if rank == 0:
            print("Pattern 3 requires number of processes = 1 + 4*i (i >= 1).")
        return

    num_pipelines = num_workers // 4
    MANAGER = 0

    TAG_MGR_TO_1 = 30
    TAG_1_TO_2 = 31
    TAG_2_TO_3 = 32
    TAG_3_TO_4 = 33
    TAG_4_TO_MGR = 34
    TAG_STOPWORDS = 35
    TAG_VOCAB = 36

    if rank == MANAGER:
        # load data on manager
        text_path = config["text_path"]
        vocab_path = config["vocab_path"]
        stopwords_path = config["stopwords_path"]

        sentences = load_sentences(text_path)
        vocab = load_vocab(vocab_path)
        stopwords = load_stopwords(stopwords_path)

        pipeline_big_chunks = split_into_chunks(sentences, num_pipelines)

        pipelines_small_queues = []
        for big_chunk in pipeline_big_chunks:
            # use divisor 10
            small_chunks = get_dynamic_chunks(big_chunk, divisor=10)
            pipelines_small_queues.append(small_chunks)

        # send stopwords and vocab to each pipeline's stage 3 and stage 4
        for p in range(num_pipelines):
            stage3_rank = 3 + 4 * p
            stage4_rank = 4 + 4 * p
            comm.send(stopwords, dest=stage3_rank, tag=TAG_STOPWORDS)
            comm.send(vocab, dest=stage4_rank, tag=TAG_VOCAB)

        # dynamically send small chunks to each pipeline's stage 1
        max_queue_len = max(len(q) for q in pipelines_small_queues)
        
        for i in range(max_queue_len):
            for p in range(num_pipelines):
                # send if there is still chunk left
                if i < len(pipelines_small_queues[p]):
                    stage1_rank = 1 + 4 * p
                    chunk = pipelines_small_queues[p][i]
                    comm.send(chunk, dest=stage1_rank, tag=TAG_MGR_TO_1)

        # send termination signal to each pipeline's stage 1
        for p in range(num_pipelines):
            stage1_rank = 1 + 4 * p
            comm.send(None, dest=stage1_rank, tag=TAG_MGR_TO_1)

        # collect TF from each pipeline's stage 4 and merge
        global_tf = {w: 0 for w in vocab}

        for p in range(num_pipelines):
            stage4_rank = 4 + 4 * p
            partial_tf = comm.recv(source=stage4_rank, tag=TAG_4_TO_MGR)

            for w, cnt in partial_tf.items():
                global_tf[w] += cnt

        # print only words with positive count, sorted
        for w in sorted(global_tf.keys()):
            if global_tf[w] > 0:
                print(f"{w} {global_tf[w]}")

    else:
        # map this rank to (which pipeline, which stage) inside that pipeline
        pipeline_index = (rank - 1) // 4
        stage_in_pipeline = (rank - 1) % 4 + 1

        # small helpers to keep neighbor access readable
        def prev_rank(): return rank - 1
        def next_rank(): return rank + 1

        if stage_in_pipeline == 1:
            while True:
                chunk = comm.recv(source=MANAGER, tag=TAG_MGR_TO_1)
                if chunk is None:
                    comm.send(None, dest=next_rank(), tag=TAG_1_TO_2)
                    break
                lowered_chunk = [s.lower() for s in chunk]
                comm.send(lowered_chunk, dest=next_rank(), tag=TAG_1_TO_2)

        elif stage_in_pipeline == 2:
            translator = str.maketrans({ch: " " for ch in string.punctuation})
            while True:
                chunk = comm.recv(source=prev_rank(), tag=TAG_1_TO_2)
                if chunk is None:
                    comm.send(None, dest=next_rank(), tag=TAG_2_TO_3)
                    break
                no_punc_chunk = [s.translate(translator) for s in chunk]
                comm.send(no_punc_chunk, dest=next_rank(), tag=TAG_2_TO_3)

        elif stage_in_pipeline == 3:
            stopwords = comm.recv(source=MANAGER, tag=TAG_STOPWORDS)
            while True:
                chunk = comm.recv(source=prev_rank(), tag=TAG_2_TO_3)
                if chunk is None:
                    comm.send(None, dest=next_rank(), tag=TAG_3_TO_4)
                    break
                tokenized_chunk = []
                for s in chunk:
                    tokens = s.split()
                    filtered = [tok for tok in tokens if tok not in stopwords]
                    tokenized_chunk.append(filtered)
                comm.send(tokenized_chunk, dest=next_rank(), tag=TAG_3_TO_4)

        elif stage_in_pipeline == 4:
            vocab = comm.recv(source=MANAGER, tag=TAG_VOCAB)
            tf = {w: 0 for w in vocab}
            while True:
                tokenized_chunk = comm.recv(source=prev_rank(), tag=TAG_3_TO_4)
                if tokenized_chunk is None:
                    comm.send(tf, dest=MANAGER, tag=TAG_4_TO_MGR)
                    break
                for tokens in tokenized_chunk:
                    for tok in tokens:
                        if tok in vocab:
                            tf[tok] += 1

# pattern 4: End-to-End Processing in Worker Processes with Task Parallelism
def run_pattern_4(comm, rank, size, config):
    # pattern 4: 1 manager + 2 * k workers
    num_workers = size - 1

    # need an even number of workers
    if num_workers < 2 or num_workers % 2 != 0:
        if rank == 0:
            print("Pattern 4 requires number of processes = 1 + 2*i (i >= 1).")
        return

    MANAGER = 0

    TAG_PAYLOAD = 40   # manager -> worker
    TAG_EXCHANGE = 41  # worker <-> worker
    TAG_RESULT = 42    # worker -> manager

    if rank == MANAGER:
        # load data on manager
        text_path = config["text_path"]
        vocab_path = config["vocab_path"]
        stopwords_path = config["stopwords_path"]

        sentences = load_sentences(text_path)
        vocab = load_vocab(vocab_path)
        stopwords = load_stopwords(stopwords_path)

        # split sentences into num_workers chunks
        chunks = split_into_chunks(sentences, num_workers)

        # send payload to each worker
        for i, worker_rank in enumerate(range(1, size)):
            payload = {
                "chunk": chunks[i],
                "vocab": vocab,
                "stopwords": stopwords,
            }
            comm.send(payload, dest=worker_rank, tag=TAG_PAYLOAD)

        # init global tf and df
        global_tf = {w: 0 for w in vocab}
        global_df = {w: 0 for w in vocab}

        # collect results from all workers
        for worker_rank in range(1, size):
            partial = comm.recv(source=worker_rank, tag=TAG_RESULT)

            if worker_rank % 2 == 1:
                # odd ranks -> TF
                for w, cnt in partial.items():
                    global_tf[w] += cnt
            else:
                # even ranks -> DF
                for w, cnt in partial.items():
                    global_df[w] += cnt

        # print combined TF + DF
        for w in sorted(vocab):
            tf_val = global_tf[w]
            df_val = global_df[w]
            if tf_val > 0 or df_val > 0:
                print(f"{w} tf:{tf_val} df:{df_val}")

    else:
        # receive own chunk + vocab + stopwords
        payload = comm.recv(source=MANAGER, tag=TAG_PAYLOAD)
        chunk = payload["chunk"]
        vocab = payload["vocab"]
        stopwords = payload["stopwords"]

        # preprocess our own chunk locally
        # each element becomes a token list
        local_tokens = [preprocess_sentence(s, stopwords) for s in chunk]

        # decide partner rank:
        # workers are 1..size-1, pairs: (1,2), (3,4), (5,6), ...
        if rank % 2 == 1:
            partner = rank + 1
        else:
            partner = rank - 1

        # exchange preprocessed data with partner
        # odd ranks: send first, then recv
        # even ranks: recv first, then send
        if rank % 2 == 1:
            comm.send(local_tokens, dest=partner, tag=TAG_EXCHANGE)
            partner_tokens = comm.recv(source=partner, tag=TAG_EXCHANGE)
        else:
            partner_tokens = comm.recv(source=partner, tag=TAG_EXCHANGE)
            comm.send(local_tokens, dest=partner, tag=TAG_EXCHANGE)

        # now each worker holds its own tokens plus its partner's tokens
        combined_tokens = local_tokens + partner_tokens

        # odd ranks compute TF, even ranks compute DF
        if rank % 2 == 1:
            # TF on combined data
            local_tf = compute_tf_from_tokens(combined_tokens, vocab)
            comm.send(local_tf, dest=MANAGER, tag=TAG_RESULT)
        else:
            # DF on combined data
            local_df = compute_df_from_tokens(combined_tokens, vocab)
            comm.send(local_df, dest=MANAGER, tag=TAG_RESULT)



# main mpi setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if rank == 0:
    args = parse_args()
    config = {
        "pattern": args.pattern,
        "text_path": args.text,
        "vocab_path": args.vocab,
        "stopwords_path": args.stopwords,
    }

    # send the same config dict to every worker once at startup
    for dest in range(1, size):
        comm.send(config, dest=dest, tag=0)
else:
    config = comm.recv(source=0, tag=0)

pattern = config["pattern"]

if pattern == 1:
    run_pattern_1(comm, rank, size, config)
elif pattern == 2:
    run_pattern_2(comm, rank, size, config)
elif pattern == 3:
    run_pattern_3(comm, rank, size, config)
elif pattern == 4:
    run_pattern_4(comm, rank, size, config)
else:
    if rank == 0:
        print(f"Unknown pattern: {pattern}")
