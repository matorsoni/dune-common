// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:
// SPDX-FileCopyrightInfo: Copyright (C) DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

// Simplified test of BufferlessCommunicator: build(), forward(), backward().
//
// Setup: a NX x NY grid, decomposed in x. Each rank owns a block of columns
// and keeps one overlap column of each neighbour. Local memory layout:
//
//   [ owned cells (column-major in x: all NY cells of a column are adjacent) |
//     overlap cells of left neighbour | overlap cells of right neighbour ]
//
// so every halo (send and receive) is one contiguous block per neighbour,
// which is the case a zero-copy communicator is meant for.
//
// Communication pattern: forward  = owner  -> overlap
//                        backward = overlap -> owner
//
// Every check compares against a value computed from the global index. A
// failed check prints the offending entry and aborts all ranks. CHECK is used
// instead of assert() so that it also works with NDEBUG (Release builds).

#include <config.h>

#include <iostream>
#include <string>
#include <vector>

#include <mpi.h>

#include <dune/common/enumset.hh>
#include <dune/common/parallel/communicator.hh>
#include <dune/common/parallel/indexset.hh>
#include <dune/common/parallel/interface.hh>
#include <dune/common/parallel/plocalindex.hh>
#include <dune/common/parallel/remoteindices.hh>

enum GridFlags { owner, overlap };

typedef Dune::ParallelIndexSet<int, Dune::ParallelLocalIndex<GridFlags> > ParallelIndexSet;
typedef Dune::RemoteIndices<ParallelIndexSet> RemoteIndices;
typedef std::vector<double> Data;
typedef Dune::CopyGatherScatter<Data> GatherScatter;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if(!(cond)) {                                                              \
      int r_;                                                                  \
      MPI_Comm_rank(MPI_COMM_WORLD, &r_);                                      \
      std::cerr << "rank " << r_ << ": CHECK FAILED (" #cond ") " << msg       \
                << " [" << __FILE__ << ":" << __LINE__ << "]" << std::endl;    \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while(0)

// Value held by the owner of global cell g.
double ownerValue(int g) { return 2.0 * g + 1.0; }

// Value we write into overlap cells before a backward communication.
double haloValue(int g) { return -3.0 * g - 7.0; }

// Description of the local part of the grid.
struct LocalGrid
{
  std::vector<int> globalOf;    // global index of each local index
  std::vector<char> isOwner;    // 1: owned cell, 0: overlap cell
  std::vector<char> isShared;   // owned cell that a neighbour holds as overlap
  std::size_t size() const { return globalOf.size(); }
};

// Fills indexSet and returns the local description. NX columns, NY cells per column.
LocalGrid setupGrid(MPI_Comm comm, int NX, int NY, ParallelIndexSet& indexSet,
                    bool reverseOverlap = false)
{
  int rank, procs;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &procs);

  // Owned columns [start, end); the first NX%procs ranks get one extra column.
  const int nx = NX / procs;
  const int mod = NX % procs;
  const int start = (rank < mod) ? rank * (nx + 1) : mod + rank * nx;
  const int end = start + ((rank < mod) ? nx + 1 : nx);
  const bool hasLeft = rank > 0;
  const bool hasRight = rank < procs - 1;

  LocalGrid grid;
  indexSet.beginResize();

  auto addCell = [&](int i, int j, GridFlags flag) {
    const int local = static_cast<int>(grid.size());
    const int global = i + j * NX;
    const bool shared = (flag == owner) &&
                        ((i == start && hasLeft) || (i == end - 1 && hasRight));
    const bool isPublic = shared || (flag == overlap);
    indexSet.add(global, Dune::ParallelLocalIndex<GridFlags>(local, flag, isPublic));
    grid.globalOf.push_back(global);
    grid.isOwner.push_back(flag == owner);
    grid.isShared.push_back(shared);
  };

  for(int i = start; i < end; ++i)
    for(int j = 0; j < NY; ++j)
      addCell(i, j, owner);
  // With reverseOverlap the local indices of each overlap block are DEscending in
  // the global index, so the receive lists are not consecutive in memory.
  auto jj = [&](int j) { return reverseOverlap ? NY - 1 - j : j; };
  if(hasLeft)
    for(int j = 0; j < NY; ++j)
      addCell(start - 1, jj(j), overlap);
  if(hasRight)
    for(int j = 0; j < NY; ++j)
      addCell(end, jj(j), overlap);

  indexSet.endResize();
  return grid;
}

// Prints a vector rank by rank, in rank order.
void printOrdered(MPI_Comm comm, const std::string& title, const Data& v)
{
  int rank, procs;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &procs);
  MPI_Barrier(comm);
  if(rank == 0)
    std::cout << title << std::endl;
  for(int r = 0; r < procs; ++r) {
    if(r == rank) {
      std::cout << "  rank " << rank << ": {";
      for(std::size_t k = 0; k < v.size(); ++k)
        std::cout << (k ? ", " : " ") << v[k];
      std::cout << " }" << std::endl << std::flush;
    }
    MPI_Barrier(comm);
  }
}

void printGlobalIds(MPI_Comm comm, const LocalGrid& grid)
{
  Data ids(grid.globalOf.begin(), grid.globalOf.end());
  printOrdered(comm, "Global index of each local entry:", ids);
}

// ---------------------------------------------------------------------------
// Test 1: build<Data>(interface) and in-place forward(data) / backward(data).
// ---------------------------------------------------------------------------
void testInPlace(MPI_Comm comm, int NX, int NY)
{
  int rank;
  MPI_Comm_rank(comm, &rank);
  if(rank == 0)
    std::cout << "\n=== Test 1: in-place forward/backward (NX=" << NX << ", NY=" << NY
              << ") ===" << std::endl;

  ParallelIndexSet indexSet;
  LocalGrid grid = setupGrid(comm, NX, NY, indexSet);
  printGlobalIds(comm, grid);

  RemoteIndices remote(indexSet, indexSet, comm);
  remote.rebuild<false>();

  Dune::Interface iface;
  iface.build(remote, Dune::EnumItem<GridFlags, owner>(), Dune::EnumItem<GridFlags, overlap>());

  Dune::BufferlessCommunicator communicator;
  communicator.build<Data>(iface);

  // Owners hold ownerValue(g); overlap cells hold a sentinel.
  Data data(grid.size(), -1.0);
  for(std::size_t k = 0; k < grid.size(); ++k)
    if(grid.isOwner[k])
      data[k] = ownerValue(grid.globalOf[k]);
  printOrdered(comm, "Before forward:", data);

  // forward: owner -> overlap. Afterwards every cell holds ownerValue(global).
  int procs;
  MPI_Comm_size(comm, &procs);
  const std::size_t nb = (rank > 0) + (rank < procs - 1);   // neighbours (non-empty lists)

  communicator.forward<GatherScatter>(data);
  printOrdered(comm, "After forward:", data);
  // CopyGatherScatter + std::vector<double> + consecutive overlap blocks:
  // every receive must have gone straight into the vector.
  CHECK(communicator.directReceives() == nb && communicator.bufferedReceives() == 0,
        "forward direct=" << communicator.directReceives()
        << " buffered=" << communicator.bufferedReceives() << " expected direct=" << nb);

  for(std::size_t k = 0; k < grid.size(); ++k)
    CHECK(data[k] == ownerValue(grid.globalOf[k]),
          "forward: local=" << k << " global=" << grid.globalOf[k]
          << " got=" << data[k] << " expected=" << ownerValue(grid.globalOf[k]));

  // backward: overlap -> owner. Write distinct values into the overlap cells
  // first, so that a copy from them is distinguishable from the old values.
  for(std::size_t k = 0; k < grid.size(); ++k)
    if(!grid.isOwner[k])
      data[k] = haloValue(grid.globalOf[k]);
  printOrdered(comm, "Before backward:", data);

  communicator.backward<GatherScatter>(data);
  printOrdered(comm, "After backward:", data);
  CHECK(communicator.directReceives() == 2 * nb && communicator.bufferedReceives() == 0,
        "backward direct=" << communicator.directReceives()
        << " buffered=" << communicator.bufferedReceives() << " expected direct=" << 2 * nb);

  for(std::size_t k = 0; k < grid.size(); ++k) {
    // overlap cells are only sent, never written; shared owner cells receive the
    // neighbour's overlap value; interior owner cells are not touched.
    const double expected = (!grid.isOwner[k] || grid.isShared[k])
                              ? haloValue(grid.globalOf[k])
                              : ownerValue(grid.globalOf[k]);
    CHECK(data[k] == expected,
          "backward: local=" << k << " global=" << grid.globalOf[k]
          << " got=" << data[k] << " expected=" << expected);
  }

  MPI_Barrier(comm);
  if(rank == 0)
    std::cout << "Test 1 passed." << std::endl;
}

// ---------------------------------------------------------------------------
// Test 2: build(source, dest, interface) and forward(source, dest) /
// backward(source, dest) with two different arrays.
// ---------------------------------------------------------------------------
void testTwoArrays(MPI_Comm comm, int NX, int NY)
{
  int rank;
  MPI_Comm_rank(comm, &rank);
  if(rank == 0)
    std::cout << "\n=== Test 2: separate source/dest arrays (NX=" << NX << ", NY=" << NY
              << ") ===" << std::endl;

  ParallelIndexSet indexSet;
  LocalGrid grid = setupGrid(comm, NX, NY, indexSet);

  RemoteIndices remote(indexSet, indexSet, comm);
  remote.rebuild<false>();

  Dune::Interface iface;
  iface.build(remote, Dune::EnumItem<GridFlags, owner>(), Dune::EnumItem<GridFlags, overlap>());

  Data source(grid.size(), -1.0), dest(grid.size(), -1.0);
  for(std::size_t k = 0; k < grid.size(); ++k)
    if(grid.isOwner[k])
      source[k] = ownerValue(grid.globalOf[k]);

  Dune::BufferlessCommunicator communicator;
  communicator.build(source, dest, iface);

  // forward: source(owner) -> dest(overlap). dest owner cells stay untouched.
  communicator.forward<GatherScatter>(source, dest);
  printOrdered(comm, "dest after forward(source, dest):", dest);

  for(std::size_t k = 0; k < grid.size(); ++k) {
    const double expected = grid.isOwner[k] ? -1.0 : ownerValue(grid.globalOf[k]);
    CHECK(dest[k] == expected,
          "forward(src,dst): local=" << k << " global=" << grid.globalOf[k]
          << " got=" << dest[k] << " expected=" << expected);
  }

  // backward: dest(overlap) -> source(owner). Only shared owner cells change.
  for(std::size_t k = 0; k < grid.size(); ++k)
    if(!grid.isOwner[k])
      dest[k] = haloValue(grid.globalOf[k]);

  communicator.backward<GatherScatter>(source, dest);
  printOrdered(comm, "source after backward(source, dest):", source);

  for(std::size_t k = 0; k < grid.size(); ++k) {
    double expected;
    if(!grid.isOwner[k])
      expected = -1.0;                           // never written in source
    else if(grid.isShared[k])
      expected = haloValue(grid.globalOf[k]);    // overwritten by the neighbour
    else
      expected = ownerValue(grid.globalOf[k]);   // interior: untouched
    CHECK(source[k] == expected,
          "backward(src,dst): local=" << k << " global=" << grid.globalOf[k]
          << " got=" << source[k] << " expected=" << expected);
  }

  MPI_Barrier(comm);
  if(rank == 0)
    std::cout << "Test 2 passed." << std::endl;
}

// A copy policy that does NOT declare isCopy: must always use the buffered path.
struct PlainCopyGatherScatter
{
  typedef Data::value_type IndexedType;
  static const IndexedType& gather(const Data& v, std::size_t i) { return v[i]; }
  static void scatter(Data& v, const IndexedType& x, std::size_t i) { v[i] = x; }
};

// ---------------------------------------------------------------------------
// Test 3: in-place forward + backward with a policy and layout chosen so that
// the communicator must (or must not) take the direct path. Results must be
// identical in all cases; only the counters differ.
//   reverseOverlap=false, isCopy policy   -> direct
//   reverseOverlap=true,  isCopy policy   -> fallback (non-consecutive receive list)
//   reverseOverlap=false, plain policy    -> fallback (no isCopy)
// ---------------------------------------------------------------------------
template<class GS>
void testMode(MPI_Comm comm, int NX, int NY, bool reverseOverlap, bool expectDirectForward,
              const char* name)
{
  int rank, procs;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &procs);
  if(rank == 0)
    std::cout << "\n=== Test 3: " << name << " ===" << std::endl;

  ParallelIndexSet indexSet;
  LocalGrid grid = setupGrid(comm, NX, NY, indexSet, reverseOverlap);
  RemoteIndices remote(indexSet, indexSet, comm);
  remote.rebuild<false>();
  Dune::Interface iface;
  iface.build(remote, Dune::EnumItem<GridFlags, owner>(), Dune::EnumItem<GridFlags, overlap>());

  Dune::BufferlessCommunicator communicator;
  communicator.build<Data>(iface);

  const std::size_t nb = (rank > 0) + (rank < procs - 1);

  Data data(grid.size(), -1.0);
  for(std::size_t k = 0; k < grid.size(); ++k)
    if(grid.isOwner[k])
      data[k] = ownerValue(grid.globalOf[k]);

  communicator.forward<GS>(data);
  for(std::size_t k = 0; k < grid.size(); ++k)
    CHECK(data[k] == ownerValue(grid.globalOf[k]), name << ": forward local=" << k);
  CHECK(communicator.directReceives() == (expectDirectForward ? nb : 0),
        name << ": forward direct=" << communicator.directReceives());
  CHECK(communicator.bufferedReceives() == (expectDirectForward ? 0 : nb),
        name << ": forward buffered=" << communicator.bufferedReceives());

  for(std::size_t k = 0; k < grid.size(); ++k)
    if(!grid.isOwner[k])
      data[k] = haloValue(grid.globalOf[k]);
  communicator.backward<GS>(data);
  for(std::size_t k = 0; k < grid.size(); ++k) {
    const double expected = (!grid.isOwner[k] || grid.isShared[k])
                              ? haloValue(grid.globalOf[k])
                              : ownerValue(grid.globalOf[k]);
    CHECK(data[k] == expected, name << ": backward local=" << k << " got=" << data[k]);
  }

  // Call forward again: the communicator must be reusable.
  for(std::size_t k = 0; k < grid.size(); ++k)
    if(!grid.isOwner[k])
      data[k] = -1.0;
  communicator.forward<GS>(data);
  for(std::size_t k = 0; k < grid.size(); ++k)
    CHECK(data[k] == (grid.isOwner[k] && grid.isShared[k] ? haloValue(grid.globalOf[k])
                                                          : (grid.isOwner[k] ? ownerValue(grid.globalOf[k])
                                                                             : data[k])) || !grid.isOwner[k],
          name << ": second forward local=" << k);

  MPI_Barrier(comm);
  if(rank == 0)
    std::cout << name << " passed." << std::endl;
}

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // Reverse the rank order, so nothing can assume that rank == position.
  MPI_Comm comm;
  MPI_Comm_split(MPI_COMM_WORLD, 0, size - 1 - rank, &comm);

  const int NX = 10, NY = 2;   // NX >= number of ranks
  testInPlace(comm, NX, NY);
  testTwoArrays(comm, NX, NY);
  testMode<GatherScatter>(comm, NX, NY, false, true,  "isCopy policy, consecutive halo (direct)");
  testMode<GatherScatter>(comm, NX, NY, true,  false, "isCopy policy, reversed halo (fallback)");
  testMode<PlainCopyGatherScatter>(comm, NX, NY, false, false, "policy without isCopy (fallback)");

  if(rank == 0)
    std::cout << "\nAll tests passed." << std::endl;

  MPI_Comm_free(&comm);
  MPI_Finalize();
  return 0;
}
