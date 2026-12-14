#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>

int main(int argc, char **argv)
{
    int rank, processes, provided;
    int n = 0, m = 0, start = 0;
    int *offsets = NULL, *edges = NULL;

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (provided < MPI_THREAD_FUNNELED)
        MPI_Abort(MPI_COMM_WORLD, 1);

    int valid = 1;
    if (rank == 0) {
        FILE *file = argc == 3 ? fopen(argv[1], "r") : NULL;
        if (!file || fscanf(file, "%d%d", &n, &m) != 2 ||
            n <= 0 || n >= INT_MAX || m < 0) {
            valid = 0;
        } else {
            char *end;
            long value = strtol(argv[2], &end, 10);
            if (end == argv[2] || *end != '\0' || value < 0 || value >= n)
                valid = 0;
            else
                start = (int)value;
        }

        if (valid) {
            int *from = malloc((size_t)(m ? m : 1) * sizeof(int));
            int *to = malloc((size_t)(m ? m : 1) * sizeof(int));
            offsets = calloc((size_t)n + 1, sizeof(int));
            edges = malloc((size_t)(m ? m : 1) * sizeof(int));
            if (!from || !to || !offsets || !edges)
                MPI_Abort(MPI_COMM_WORLD, 1);

            for (int i = 0; i < m; i++) {
                if (fscanf(file, "%d%d", &from[i], &to[i]) != 2 ||
                    from[i] < 0 || from[i] >= n || to[i] < 0 || to[i] >= n) {
                    valid = 0;
                    break;
                }
                offsets[from[i] + 1]++;
            }
            if (valid) {
                for (int v = 0; v < n; v++)
                    offsets[v + 1] += offsets[v];
                int *position = malloc((size_t)n * sizeof(int));
                if (!position)
                    MPI_Abort(MPI_COMM_WORLD, 1);
                memcpy(position, offsets, (size_t)n * sizeof(int));
                for (int i = 0; i < m; i++)
                    edges[position[from[i]]++] = to[i];
                free(position);
            }
            free(from);
            free(to);
        }
        if (file)
            fclose(file);
        if (!valid)
            fprintf(stderr, "Usage: bfs graph.txt start (valid directed edge list required)\n");
    }

    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!valid) {
        free(offsets);
        free(edges);
        MPI_Finalize();
        return 1;
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&start, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        offsets = malloc(((size_t)n + 1) * sizeof(int));
        edges = malloc((size_t)(m ? m : 1) * sizeof(int));
        if (!offsets || !edges)
            MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Bcast(offsets, n + 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(edges, m, MPI_INT, 0, MPI_COMM_WORLD);

    omp_set_dynamic(0);
    int threads = omp_get_max_threads();
    omp_sched_t schedule;
    int chunk;
    omp_get_schedule(&schedule, &chunk);
    int *frontier = malloc((size_t)n * sizeof(int));
    int *next = malloc((size_t)n * sizeof(int));
    int *dist = malloc((size_t)n * sizeof(int));
    int *seq = rank == 0 ? malloc((size_t)n * sizeof(int)) : NULL;
    int *local = malloc((size_t)n * sizeof(int));
    int *global = malloc((size_t)n * sizeof(int));
    int *sizes = malloc((size_t)n * sizeof(int));
    size_t cells = (size_t)n * threads;
    unsigned char *candidates = malloc(cells);
    if (!frontier || !next || !dist || !local || !global || !sizes ||
        !candidates || (rank == 0 && !seq))
        MPI_Abort(MPI_COMM_WORLD, 1);

    double sequential_time = 0.0, parallel_time = 0.0;
    int levels = 0, processed = 0, max_frontier = 0;
    for (int run = -1; run < 5; run++) {
        if (rank == 0) {
            double begin = MPI_Wtime();
            for (int v = 0; v < n; v++)
                seq[v] = -1;
            int count = 1;
            frontier[0] = start;
            seq[start] = 0;
            for (int i = 0; i < count; i++) {
                int v = frontier[i];
                for (int j = offsets[v]; j < offsets[v + 1]; j++) {
                    int u = edges[j];
                    if (seq[u] == -1) {
                        seq[u] = seq[v] + 1;
                        frontier[count++] = u;
                    }
                }
            }
            if (run >= 0)
                sequential_time += MPI_Wtime() - begin;
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double begin = MPI_Wtime();
        for (int v = 0; v < n; v++)
            dist[v] = -1;
        frontier[0] = start;
        dist[start] = 0;
        int count = 1;
        levels = 0;
        processed = 0;
        max_frontier = 0;

        while (count > 0) {
            sizes[levels] = count;
            if (count > max_frontier)
                max_frontier = count;
            int work = count / processes + (rank < count % processes);
            processed += work;

            memset(candidates, 0, cells);
#pragma omp parallel
            {
                unsigned char *mine = candidates + (size_t)omp_get_thread_num() * n;
#pragma omp for schedule(runtime)
                for (int i = 0; i < work; i++) {
                    int v = frontier[rank + i * processes];
                    for (int j = offsets[v]; j < offsets[v + 1]; j++) {
                        int u = edges[j];
                        if (dist[u] == -1)
                            mine[u] = 1;
                    }
                }
            }
            for (int u = 0; u < n; u++) {
                local[u] = 0;
                for (int t = 0; t < threads && !local[u]; t++)
                    local[u] = candidates[(size_t)t * n + u];
            }
            MPI_Allreduce(local, global, n, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            count = 0;
            levels++;
            for (int u = 0; u < n; u++)
                if (global[u] && dist[u] == -1) {
                    dist[u] = levels;
                    next[count++] = u;
                }
            int *swap = frontier;
            frontier = next;
            next = swap;
        }
        double elapsed = MPI_Wtime() - begin;
        double slowest;
        MPI_Reduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0 && run >= 0)
            parallel_time += slowest;
    }

    int differences = 0;
    printf("rank=%d processed=%d\n", rank, processed);
    if (rank == 0) {
        int unreachable = 0;
        for (int v = 0; v < n; v++) {
            if (seq[v] != dist[v])
                differences++;
            if (dist[v] == -1)
                unreachable++;
        }
        sequential_time /= 5;
        parallel_time /= 5;
        double speedup = parallel_time > 0 ? sequential_time / parallel_time : 0;
        printf("N=%d M=%d start=%d processes=%d threads=%d schedule=%d chunk=%d\n",
               n, m, start, processes, threads, (int)schedule, chunk);
        printf("levels=%d max_frontier=%d unreachable=%d differences=%d\n",
               levels, max_frontier, unreachable, differences);
        printf("seq=%.9f par=%.9f speedup=%.6f efficiency=%.6f\n",
               sequential_time, parallel_time, speedup, speedup / processes / threads);
        printf("frontiers:");
        for (int i = 0; i < levels; i++)
            printf(" %d", sizes[i]);
        putchar('\n');
    }
    MPI_Bcast(&differences, 1, MPI_INT, 0, MPI_COMM_WORLD);

    free(candidates);
    free(sizes);
    free(global);
    free(local);
    free(seq);
    free(dist);
    free(next);
    free(frontier);
    free(edges);
    free(offsets);
    MPI_Finalize();
    return differences != 0;
}
