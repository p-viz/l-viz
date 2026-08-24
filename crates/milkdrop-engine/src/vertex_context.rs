use evalexpr::*;
use std::collections::HashMap;

pub struct VertexContext<'a, 'b> {
    pub local_vars: &'b mut HashMap<String, Value>,
    pub parent: &'a HashMapContext,
}

impl<'a, 'b> Context for VertexContext<'a, 'b> {
    fn get_value(&self, identifier: &str) -> Option<&Value> {
        self.local_vars
            .get(identifier)
            .or_else(|| self.parent.get_value(identifier))
    }

    fn call_function(&self, identifier: &str, argument: &Value) -> Result<Value, EvalexprError> {
        self.parent.call_function(identifier, argument)
    }
}

impl<'a, 'b> ContextWithMutableVariables for VertexContext<'a, 'b> {
    fn set_value(&mut self, identifier: String, value: Value) -> Result<(), EvalexprError> {
        self.local_vars.insert(identifier, value);
        Ok(())
    }
}
