"""Build the additive loader binding against the installed Cerium runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess


DEVICE_METHOD = """
  DevicePointer<T> shared_view() const {
    DevicePointer<T> result;
    result.memory_handle_ = memory_handle_;
    result.n_ = n_;
    result.ptr_ = ptr_;
    result.stream_ = stream_;
    result.is_uvm_ = is_uvm_;
    return result;
  }
"""

FUNCTION_METHODS = """
  void share_immutable_inputs_from(const CeriumFunction &source,
      const std::map<std::string, std::string> &mapping) {
    for (size_t tid = 0; tid < program_memory_local_.size(); ++tid)
      for (const auto &item : mapping)
        program_memory_local_[tid][item.first] = source.program_memory_local_[tid].at(item.second);
  }

  void release_input_staging() {
    program_memory_.clear();
  }

  std::map<std::string, std::pair<uint64_t, uint64_t>> argument_layout() const {
    std::map<std::string, std::pair<uint64_t, uint64_t>> result;
    for (size_t tid = 0; tid < function_args_local_.size(); ++tid)
      for (const auto &item : function_args_local_[tid])
        result[std::to_string(tid) + ":" + item.first] = {
          reinterpret_cast<uint64_t>(item.second->data()),
          item.second->size() * sizeof(LimbT::Element_t)};
    return result;
  }

  void zero_argument_buffers() {
    for (size_t tid = 0; tid < function_args_local_.size(); ++tid) {
      CUDA::setDevice(tid);
      for (auto &item : function_args_local_[tid]) {
        auto error = cudaMemset(item.second->data(), 0,
                               item.second->size() * sizeof(LimbT::Element_t));
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
      }
    }
    CUDA::deviceSynchronize();
  }

  void initialize_weight_holder(uint32_t num_gpus) {
    partitions = num_gpus;
    num_gpus_compiled = num_gpus;
  }

  void share_remapables_from(const CeriumFunction &source) {
    remapable_program_memory_ = source.remapable_program_memory_;
    remapable_program_memory_local_ = source.remapable_program_memory_local_;
    remapables_size_ = source.remapables_size_;
    remapables_type_ = source.remapables_type_;
    remapable_pointers_.clear();
    for (const auto &item : source.remapable_pointers_) {
      auto &target = remapable_pointers_[item.first];
      for (const auto &pointer : item.second)
        target.push_back(pointer.shared_view());
    }
    remapable_pointers_explicit_copy_.clear();
    for (const auto &pointer : source.remapable_pointers_explicit_copy_)
      remapable_pointers_explicit_copy_.push_back(pointer.shared_view());
  }

  void release_remapable_staging() {
    remapable_program_memory_.clear();
  }

  void offload_remapables_to_host() {
    if (remapables_type_ != RemapablesType::UVM)
      throw std::logic_error("Host offload requires managed remapable weights");
    auto stream = CUDA::createStream();
    for (auto &item : remapable_pointers_)
      for (auto &pointer : item.second)
        CUDA::memPrefetchDeviceToHostAsync(pointer.get(),
            pointer.n() * sizeof(LimbT::Element_t), stream);
    CUDA::streamSynchronize(stream);
  }
"""


def replace_once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError(f"Unexpected Cerium source: expected one occurrence of {marker!r}")
    return text.replace(marker, replacement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.output = args.output.resolve()
    built = args.root / "build/cerium/python/cerium"
    target = built / "runtime/CMakeFiles/cerium_runtime_py_12.dir"
    if not (target / "flags.make").is_file():
        parser.error("Build upstream Cerium for Python 3.12 before adding the loader binding.")
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "source"
    runtime = args.root / "cerium/runtime"
    for pattern in ("*.h", "*.hpp", "*.cuh"):
        for original in runtime.rglob(pattern):
            header = source / original.relative_to(args.root)
            header.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, header)
    pointer_header = source / "cerium/runtime/cuda/device_pointer.h"
    text = pointer_header.read_text()
    marker = "  inline T *get() { return ptr_.get(); }"
    pointer_header.write_text(replace_once(text, marker, DEVICE_METHOD + "\n" + marker))
    function_header = source / "cerium/runtime/execution/function.h"
    text = function_header.read_text()
    marker = "  auto function_name() { return function_name_; }"
    function_header.write_text(replace_once(text, marker, marker + "\n" + FUNCTION_METHODS))
    evaluator_header = source / "cerium/runtime/execution/evaluator.h"
    text = evaluator_header.read_text()
    marker = "  void set_input_bases("
    method = '''  void zero_temporary_buffers() {
    for (auto *memory : {&input_limbs_ptr_, &output_limbs_ptr_}) {
      auto error = cudaMemset(memory->get(), 0, memory->n() * sizeof(LimbT::Element_t));
      if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
  }

'''
    text = replace_once(text, marker, method + marker)
    evaluator_header.write_text(text)
    program_header = source / "cerium/runtime/execution/program.h"
    text = program_header.read_text()
    text = replace_once(text, "  void run_program();", '''  void zero_workspace() {
    for (size_t tid = 0; tid < register_files_memory_.size(); ++tid) {
      CUDA::setDevice(tid);
      auto &memory = register_files_memory_[tid];
      auto error = cudaMemset(memory.get(), 0, memory.n() * sizeof(LimbT::Element_t));
      if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
      for (auto &unit : base_conversion_units_memory_[tid])
        unit->zero_temporary_buffers();
    }
    CUDA::deviceSynchronize();
  }
  void run_program();''')
    program_header.write_text(text)
    original_wrapper = args.root / "cerium/python/runtime/wrapper.cpp"
    wrapper = source / "cerium/python/runtime/wrapper.cpp"
    wrapper.parent.mkdir(parents=True)
    text = '#include <cuda_runtime_api.h>\n' + original_wrapper.read_text()
    marker = '      .def("get_program_outputs",'
    additions = '''      .def("initialize_weight_holder", &Cerium::Runtime::CeriumFunction::initialize_weight_holder)
      .def("share_immutable_inputs_from", &Cerium::Runtime::CeriumFunction::share_immutable_inputs_from)
      .def("release_input_staging", &Cerium::Runtime::CeriumFunction::release_input_staging)
      .def("zero_argument_buffers", &Cerium::Runtime::CeriumFunction::zero_argument_buffers)
      .def("argument_layout", &Cerium::Runtime::CeriumFunction::argument_layout)
      .def("share_remapables_from", &Cerium::Runtime::CeriumFunction::share_remapables_from,
           py::keep_alive<1, 2>())
      .def("release_remapable_staging", &Cerium::Runtime::CeriumFunction::release_remapable_staging)
      .def("offload_remapables_to_host", &Cerium::Runtime::CeriumFunction::offload_remapables_to_host)
      .def("run", &Cerium::Runtime::CeriumFunction::run_program_multithread)
'''
    text = replace_once(text, marker, additions + marker)
    text = replace_once(text, '      .def("make_program",', '''      .def("prepare_functions", &Cerium::Runtime::Program::make_cerium_functions,
           py::keep_alive<1, 0>())
      .def("zero_workspace", &Cerium::Runtime::Program::zero_workspace)
      .def("make_program",''')
    marker = '      .def("copy_ciphertext_inputs_to_gpu",'
    text = replace_once(text, marker, '''      .def("create_cuda_graph", &Cerium::Runtime::CeriumFunction::create_cuda_graph)
      .def("create_program_multithread", &Cerium::Runtime::CeriumFunction::create_program_multithread)
''' + marker)
    wrapper.write_text(text)
    package = args.output / "python/cerium"
    package.mkdir(parents=True)
    for original in built.iterdir():
        if original.name not in ("runtime", "__pycache__"):
            (package / original.name).symlink_to(original)
    destination = package / "runtime"
    destination.mkdir()
    shutil.copyfile(built / "runtime/__init__.py", destination / "__init__.py")
    flags = {}
    for line in (target / "flags.make").read_text().splitlines():
        if line.startswith("CXX_"):
            key, value = line.split("=", 1)
            flags[key.strip()] = shlex.split(value)
    object_file = args.output / "wrapper.o"
    command = ["/usr/bin/g++-12", "-I" + str(source), *flags["CXX_DEFINES"],
               *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"], "-c", str(wrapper), "-o", str(object_file)]
    subprocess.run(command, check=True)
    command = shlex.split((target / "link.txt").read_text())
    index = command.index("-o")
    library = destination / Path(command[index + 1]).name
    command[index + 1] = str(library)
    command = [str(object_file) if value.endswith("wrapper.cpp.o") else value for value in command]
    subprocess.run(command, cwd=built / "runtime", check=True)
    manifest = {
        "scope": "Python binding and inline loader helpers",
        "files": {str(path.relative_to(args.output)): sha256(path.read_bytes()).hexdigest()
                  for path in (pointer_header, function_header, evaluator_header, program_header, wrapper, library)},
        "original_wrapper_sha256": sha256(original_wrapper.read_bytes()).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
