#ifdef SWIGPYTHON

%typemap(out) ByteArray
%{
    {
        $result = PyBytes_FromStringAndSize(reinterpret_cast<const char*>($1.Data()), $1.Length());
        if ($1.Length() > 0) delete[] $1.Data();
    }
%}

%typemap(out) std::shared_ptr<QueryResult>
%{
    if (PyErr_Occurred())
    {
        SWIG_fail;
    }
    if (!$1)
    {
        Py_INCREF(Py_None);
        $result = Py_None;
    }
    else
    {
        $result = PyTuple_New(4);
        int resNum = $1->GetResultNum();
        auto dstVecIDs = PyList_New(resNum);
        auto dstVecDists = PyList_New(resNum);
        auto dstMetadata = PyList_New(resNum);
        auto dstRelaxMono = PyList_New(resNum);
        int i = 0;
        for (const auto& res : *($1))
        {
            PyList_SetItem(dstVecIDs, i, PyInt_FromLong(res.VID));
            PyList_SetItem(dstVecDists, i, PyFloat_FromDouble(res.Dist));
            PyList_SetItem(dstRelaxMono, i, PyBool_FromLong(res.RelaxedMono));
            if (!$1->WithMeta())
            {
                Py_INCREF(Py_None);
                PyList_SetItem(dstMetadata, i, Py_None);
            }
            i++;
        }
    
        if ($1->WithMeta()) 
        {
            for (i = 0; i < resNum; ++i)
            {
                const auto& metadata = $1->GetMetadata(i);
                PyList_SetItem(dstMetadata, i, PyBytes_FromStringAndSize(reinterpret_cast<const char*>(metadata.Data()),
                                                                         metadata.Length()));
            }
        }

        PyTuple_SetItem($result, 0, dstVecIDs);
        PyTuple_SetItem($result, 1, dstVecDists);
        PyTuple_SetItem($result, 2, dstMetadata);
        PyTuple_SetItem($result, 3, dstRelaxMono);
    }
%}

%typemap(out) std::shared_ptr<RemoteSearchResult>
%{
    {
        $result = PyTuple_New(4);
        auto dstVecIDs = PyList_New(0);
        auto dstVecDists = PyList_New(0);
        auto dstMetadata = PyList_New(0);
        auto dstRelaxMono = PyList_New(0);
        for (const auto& indexRes : $1->m_allIndexResults)
        {
            for (const auto& res : indexRes.m_results)
            {
                PyList_Append(dstVecIDs, PyInt_FromLong(res.VID));
                PyList_Append(dstVecDists, PyFloat_FromDouble(res.Dist));
                if (res.RelaxedMono) PyList_Append(dstRelaxMono, Py_True);
                else PyList_Append(dstRelaxMono, Py_False);
            }

            if (indexRes.m_results.WithMeta()) 
            {
                for (int i = 0; i < indexRes.m_results.GetResultNum(); ++i)
                {
                    const auto& metadata = indexRes.m_results.GetMetadata(i);
                    PyList_Append(dstMetadata, PyBytes_FromStringAndSize(reinterpret_cast<const char*>(metadata.Data()),
                                                                         metadata.Length()));
                }
            }
        }
        PyTuple_SetItem($result, 0, dstVecIDs);
        PyTuple_SetItem($result, 1, dstVecDists);
        PyTuple_SetItem($result, 2, dstMetadata);
        PyTuple_SetItem($result, 3, dstRelaxMono);
    }
%}


%{
struct PyBufferHolder
{
    PyBufferHolder() : shouldRelease(false) { }

    ~PyBufferHolder()
    {
        if (shouldRelease)
        {
            PyBuffer_Release(&buff);
        }
    }

    Py_buffer buff;

    bool shouldRelease;
};

struct PyFilterCallable
{
    std::shared_ptr<PyObject> m_callable;

    explicit PyFilterCallable(PyObject* obj)
        : m_callable(obj, [](PyObject* p) {
              if (p != nullptr && Py_IsInitialized())
              {
                  PyGILState_STATE gstate = PyGILState_Ensure();
                  Py_DECREF(p);
                  PyGILState_Release(gstate);
              }
          })
    {
        Py_INCREF(obj);
    }

    bool operator()(const SPTAG::ByteArray& meta) const
    {
        PyGILState_STATE gstate = PyGILState_Ensure();
        if (PyErr_Occurred())
        {
            PyGILState_Release(gstate);
            return false;
        }
        const char* rawPtr = (meta.Data() != nullptr) ? reinterpret_cast<const char*>(meta.Data()) : "";
        PyObject* arg = PyBytes_FromStringAndSize(rawPtr, static_cast<Py_ssize_t>(meta.Length()));
        if (arg == nullptr)
        {
            PyGILState_Release(gstate);
            return false;
        }
        PyObject* res = PyObject_CallFunctionObjArgs(m_callable.get(), arg, NULL);
        Py_DECREF(arg);
        if (res == nullptr)
        {
            PyGILState_Release(gstate);
            return false;
        }
        int truthy = PyObject_IsTrue(res);
        Py_DECREF(res);
        PyGILState_Release(gstate);
        return truthy > 0;
    }
};
%}

%typemap(typecheck, precedence=SWIG_TYPECHECK_STRING) ByteArray
%{
#if (PY_VERSION_HEX >= 0x03030000)
    $1 = (PyBytes_Check($input) || PyObject_CheckBuffer($input) || PyUnicode_Check($input)) ? 1 : 0;
#else
    $1 = (PyBytes_Check($input) || PyObject_CheckBuffer($input)) ? 1 : 0;
#endif
%}

%typemap(typecheck, precedence=SWIG_TYPECHECK_POINTER) std::function<bool(const SPTAG::ByteArray&)>
%{
    $1 = ($input == Py_None || PyCallable_Check($input)) ? 1 : 0;
%}

%typemap(in) std::function<bool(const SPTAG::ByteArray&)>
%{
    if ($input == Py_None)
    {
        $1 = nullptr;
    }
    else if (PyCallable_Check($input))
    {
        $1 = PyFilterCallable($input);
    }
    else
    {
        PyErr_SetString(PyExc_TypeError, "Expected a Python callable or None for filter function.");
        SWIG_fail;
    }
%}

%typemap(in) ByteArray (PyBufferHolder bufferHolder)
%{
    if (PyBytes_Check($input))
    {
        $1 = SPTAG::ByteArray((std::uint8_t*)PyBytes_AsString($input), PyBytes_Size($input), false);
    }
    else if (PyObject_CheckBuffer($input))
    {
        if (PyObject_GetBuffer($input, &bufferHolder.buff, PyBUF_SIMPLE | PyBUF_C_CONTIGUOUS) == -1)
        {
            PyErr_SetString(PyExc_ValueError, "Failed get buffer.");
            return NULL;
        }

        bufferHolder.shouldRelease = true;
        $1 = SPTAG::ByteArray((std::uint8_t*)bufferHolder.buff.buf, bufferHolder.buff.len, false);
    }
#if (PY_VERSION_HEX >= 0x03030000)
    else if (PyUnicode_Check($input))
    {
        $1 = SPTAG::ByteArray((std::uint8_t*)PyUnicode_DATA($input), PyUnicode_GET_LENGTH($input), false);
    }
#endif

    if (nullptr == $1.Data())
    {
        PyErr_SetString(PyExc_ValueError, "Expected Bytes, Data Structure with Buffer Protocol, or Unicode String after Python 3.3 .");
        return NULL;
    }
%}

#endif
