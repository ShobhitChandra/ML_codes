from typing import List


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        # 2. For each merge step:
        #    a. Count frequency of all adjacent token pairs
        #    b. Find the most frequent pair (break ties lexicographically)
        #    c. Merge all non-overlapping occurrences left to right
        #    d. Record the merge as [token_a, token_b]
        # 3. Return the list of merges performed
        
        # Convert string into list of characters
        tokens = []

        for ch in corpus:
            tokens.append(ch)
        
        merges = []

        # Perform merges
        for step in range(num_merges):
            if len(tokens) < 2:
                break
            
            # ---------------- Count Pairs ----------------
            pairs = {}
            for i in range(len(tokens) - 1):
                first = tokens[i]
                second = tokens[i + 1]
                pair = (first, second)
                if pair in pairs:
                    pairs[pair] += 1
                else:
                    pairs[pair] = 1
                
                if len(pairs) == 0:
                    break
            
            # ---------------- Find Maximum Frequency ----------------
            best_count = 0

            for pair in pairs:

                if pairs[pair] > best_count:
                    best_count = pairs[pair]
            
            # ---------------- Collect Candidates ----------------
            candidates = []

            for pair in pairs:

                if pairs[pair] == best_count:
                    candidates.append(pair)

            candidates.sort()

            best = candidates[0]

            merges.append([
                best[0],
                best[1]
            ])
            # ---------------- Merge Tokens ----------------
            new_tokens = []
            i = 0
            while i < len(tokens):
                if (i < len(tokens) - 1 and
                    tokens[i] == best[0] and
                    tokens[i + 1] == best[1]):

                    merged = best[0] + best[1]

                    new_tokens.append(merged)

                    i += 2

                else:

                    new_tokens.append(tokens[i])

                    i += 1

            tokens = new_tokens

        return merges